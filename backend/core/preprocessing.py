"""
Voice X AI — Audio Preprocessing Module

Applies the full preprocessing pipeline to ingested audio:
1. Silence trimming — remove dead air from start/end
2. Denoising — stationary noise reduction via noisereduce
3. Loudness normalization — normalize to -16 LUFS for consistent levels
4. Chunking — split long audio into training-suitable segments

Both target and source audio pass through this pipeline, but chunking
is only used for target voice (needed for training data preparation).
"""

import numpy as np
import librosa
import soundfile as sf
import noisereduce as nr
import pyloudnorm as pyln
from pathlib import Path
from typing import Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings


def trim_silence(
    audio: np.ndarray,
    sr: int,
    top_db: float = None,
) -> np.ndarray:
    """
    Remove leading and trailing silence from audio.
    
    Args:
        audio: Input audio as float32 numpy array
        sr: Sample rate
        top_db: Threshold below peak to consider as silence
        
    Returns:
        Trimmed audio array
    """
    if top_db is None:
        top_db = abs(settings.silence_threshold_db)

    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed


def denoise(
    audio: np.ndarray,
    sr: int,
    stationary: bool = True,
    prop_decrease: float = 0.75,
) -> np.ndarray:
    """
    Reduce background noise from audio using spectral gating.
    
    Uses noisereduce library which performs well on stationary noise
    (hum, fan, AC) without destroying speech quality.
    
    Args:
        audio: Input audio as float32 numpy array
        sr: Sample rate
        stationary: If True, assumes stationary noise profile
        prop_decrease: How much to reduce noise (0.0-1.0)
        
    Returns:
        Denoised audio array
    """
    denoised = nr.reduce_noise(
        y=audio,
        sr=sr,
        stationary=stationary,
        prop_decrease=prop_decrease,
        n_fft=2048,
        hop_length=settings.hop_length,
    )
    return denoised.astype(np.float32)


def normalize_loudness(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -16.0,
) -> np.ndarray:
    """
    Normalize audio loudness to a target LUFS level.
    
    Uses EBU R128 standard for broadcast-quality loudness normalization.
    -16 LUFS is the standard for podcast/streaming audio.
    
    Args:
        audio: Input audio as float32 numpy array
        sr: Sample rate
        target_lufs: Target loudness in LUFS (default -16)
        
    Returns:
        Loudness-normalized audio array
    """
    meter = pyln.Meter(sr)

    # Measure current loudness
    current_lufs = meter.integrated_loudness(audio)

    # Handle silence / very quiet audio
    if current_lufs == float("-inf") or np.isinf(current_lufs):
        return audio

    # Normalize to target
    normalized = pyln.normalize.loudness(audio, current_lufs, target_lufs)

    # Clip to prevent clipping artifacts
    normalized = np.clip(normalized, -1.0, 1.0)

    return normalized.astype(np.float32)


def chunk_audio(
    audio: np.ndarray,
    sr: int,
    chunk_duration: float = None,
    overlap_duration: float = None,
    min_chunk_duration: float = 1.0,
) -> list[np.ndarray]:
    """
    Split audio into fixed-length overlapping chunks for training.
    
    Used only for target voice preparation — training needs consistent-length
    segments for batching.
    
    Args:
        audio: Input audio as float32 numpy array
        sr: Sample rate
        chunk_duration: Length of each chunk in seconds
        overlap_duration: Overlap between consecutive chunks in seconds
        min_chunk_duration: Minimum chunk length (shorter chunks are dropped)
        
    Returns:
        List of audio chunk arrays
    """
    if chunk_duration is None:
        chunk_duration = settings.chunk_duration_sec
    if overlap_duration is None:
        overlap_duration = settings.chunk_overlap_sec

    chunk_samples = int(chunk_duration * sr)
    overlap_samples = int(overlap_duration * sr)
    step_samples = chunk_samples - overlap_samples
    min_samples = int(min_chunk_duration * sr)

    chunks = []
    start = 0

    while start < len(audio):
        end = start + chunk_samples
        chunk = audio[start:end]

        # Only keep chunks longer than minimum duration
        if len(chunk) >= min_samples:
            # Pad the last chunk if it's shorter than chunk_duration
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
            chunks.append(chunk)

        start += step_samples

    return chunks


def preprocess_audio(
    audio: np.ndarray,
    sr: int,
    do_trim: bool = True,
    do_denoise: bool = True,
    do_normalize: bool = True,
) -> np.ndarray:
    """
    Run the full preprocessing pipeline on audio.
    
    This is the main entry point for preprocessing. Both target and source
    audio go through this pipeline.
    
    Args:
        audio: Input audio as float32 numpy array
        sr: Sample rate
        do_trim: Whether to trim silence
        do_denoise: Whether to apply noise reduction
        do_normalize: Whether to normalize loudness
        
    Returns:
        Preprocessed audio array
    """
    if do_trim:
        audio = trim_silence(audio, sr)

    if do_denoise:
        audio = denoise(audio, sr)

    if do_normalize:
        audio = normalize_loudness(audio, sr)

    return audio


def preprocess_for_training(
    audio: np.ndarray,
    sr: int,
    output_dir: Path,
) -> list[Path]:
    """
    Full preprocessing pipeline for target voice training data.
    
    Runs: preprocess → chunk → save individual chunk files.
    
    Args:
        audio: Input audio (should already be 40kHz mono)
        sr: Sample rate
        output_dir: Directory to save preprocessed chunks
        
    Returns:
        List of paths to saved chunk WAV files
    """
    # Full preprocessing
    audio = preprocess_audio(audio, sr)

    # Chunk into training segments
    chunks = chunk_audio(audio, sr)

    # Save chunks
    chunks_dir = output_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    chunk_paths = []
    for i, chunk in enumerate(chunks):
        chunk_path = chunks_dir / f"chunk_{i:04d}.wav"
        sf.write(str(chunk_path), chunk, sr, subtype="FLOAT")
        chunk_paths.append(chunk_path)

    return chunk_paths


def preprocess_for_inference(
    audio: np.ndarray,
    sr: int,
) -> np.ndarray:
    """
    Preprocessing pipeline for source voice before inference.
    
    Lighter than training preprocessing — no chunking needed since
    inference processes the full audio in one pass.
    
    Args:
        audio: Input audio (should already be 40kHz mono)
        sr: Sample rate
        
    Returns:
        Preprocessed audio array ready for feature extraction
    """
    return preprocess_audio(audio, sr)
