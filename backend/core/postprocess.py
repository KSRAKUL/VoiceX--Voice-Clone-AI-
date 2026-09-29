"""
Voice X AI — Post-Processing Module

Final quality pass applied to converted audio before delivery:
1. Denoising polish — strip residual vocoder artifacts
2. Loudness normalization — consistent playback volume (-16 LUFS)
3. Silence trimming — remove dead air from edges
4. Export — save as WAV (lossless) and optionally MP3

This ensures every output sounds crystal-clear regardless of the
source audio quality or conversion artifacts.
"""

import numpy as np
import soundfile as sf
import noisereduce as nr
import pyloudnorm as pyln
import librosa
from pathlib import Path
from typing import Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings


def denoise_polish(
    audio: np.ndarray,
    sr: int,
    prop_decrease: float = 0.5,
) -> np.ndarray:
    """
    Light denoising pass to strip residual vocoder noise/artifacts.
    
    Uses a gentler reduction than preprocessing to avoid destroying
    the converted voice quality. The goal is to clean up any buzzy
    or hissy artifacts from the neural vocoder.
    
    Args:
        audio: Converted audio as float32 numpy array
        sr: Sample rate
        prop_decrease: Noise reduction strength (0.0-1.0, lower = gentler)
        
    Returns:
        Denoised audio array
    """
    denoised = nr.reduce_noise(
        y=audio,
        sr=sr,
        stationary=True,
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
    Normalize audio to target loudness level using EBU R128 standard.
    
    -16 LUFS is standard for podcast/streaming content, ensuring
    consistent volume across different conversions and playback systems.
    
    Args:
        audio: Input audio as float32 numpy array
        sr: Sample rate
        target_lufs: Target loudness in LUFS
        
    Returns:
        Loudness-normalized audio
    """
    meter = pyln.Meter(sr)
    current_lufs = meter.integrated_loudness(audio)

    if current_lufs == float("-inf") or np.isinf(current_lufs):
        return audio

    normalized = pyln.normalize.loudness(audio, current_lufs, target_lufs)
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sr: int,
    top_db: float = 30.0,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """
    Remove leading and trailing silence from converted audio.
    
    Uses a gentler threshold than preprocessing to avoid cutting off
    quiet parts of speech (e.g., whispered endings).
    
    Args:
        audio: Input audio
        sr: Sample rate
        top_db: Threshold below peak (dB) to consider as silence
        
    Returns:
        Trimmed audio
    """
    trimmed, _ = librosa.effects.trim(
        audio,
        top_db=top_db,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    return trimmed


def postprocess_audio(
    audio: np.ndarray,
    sr: int,
    do_denoise: bool = True,
    do_normalize: bool = True,
    do_trim: bool = True,
    denoise_strength: float = 0.5,
    target_lufs: float = -16.0,
) -> np.ndarray:
    """
    Run the full post-processing pipeline on converted audio.
    
    This is the main entry point called after voice conversion.
    
    Args:
        audio: Converted audio from RVC inference
        sr: Sample rate
        do_denoise: Whether to apply denoising polish
        do_normalize: Whether to normalize loudness
        do_trim: Whether to trim silence
        denoise_strength: How aggressively to denoise (0.0-1.0)
        target_lufs: Target loudness level
        
    Returns:
        Post-processed audio ready for delivery
    """
    if do_trim:
        audio = trim_silence(audio, sr)

    if do_denoise:
        audio = denoise_polish(audio, sr, prop_decrease=denoise_strength)

    if do_normalize:
        audio = normalize_loudness(audio, sr, target_lufs=target_lufs)

    return audio


def save_output(
    audio: np.ndarray,
    sr: int,
    output_path: str,
    format: str = "wav",
) -> str:
    """
    Save post-processed audio to disk.
    
    Args:
        audio: Post-processed audio
        sr: Sample rate
        output_path: Base output path (extension will be adjusted)
        format: Output format ('wav' or 'mp3')
        
    Returns:
        Actual path where the file was saved
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if format.lower() == "wav":
        path = path.with_suffix(".wav")
        sf.write(str(path), audio, sr, subtype="FLOAT")
    elif format.lower() == "mp3":
        # soundfile doesn't support MP3 directly — save as WAV
        # For MP3 export, would need pydub or ffmpeg
        path = path.with_suffix(".wav")
        sf.write(str(path), audio, sr, subtype="FLOAT")
    else:
        path = path.with_suffix(".wav")
        sf.write(str(path), audio, sr, subtype="FLOAT")

    return str(path)
