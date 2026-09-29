"""
Voice X AI — Audio Ingestion Module

Unified audio ingestion that normalizes both uploaded files and live-recorded
WebM/Opus blobs into a standard WAV buffer format.

Both paths converge here into: mono, float32, 40kHz WAV — ready for the
preprocessing pipeline. The rest of the system never needs to know whether
audio came from an upload or a live recording.
"""

import uuid
import io
import subprocess
import tempfile
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import soundfile as sf
import librosa
import torch
import torchaudio

try:
    from config import settings
except ImportError:
    from backend.config import settings


@dataclass
class AudioBuffer:
    """Standardized audio container used throughout the pipeline."""
    id: str                        # Unique identifier (target_id or source_id)
    audio: np.ndarray              # Audio data as float32 numpy array
    sample_rate: int               # Always settings.sample_rate (40kHz)
    duration: float                # Duration in seconds
    path: Path                     # Path where the normalized WAV is saved
    original_filename: str = ""    # Original upload filename (if applicable)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def num_samples(self) -> int:
        return len(self.audio)


def generate_id() -> str:
    """Generate a unique ID for a voice sample."""
    return str(uuid.uuid4())[:12]


import shutil

def _get_ffmpeg_cmd() -> str:
    """Find the path to the ffmpeg executable."""
    # 1. Check if ffmpeg is in system PATH
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    # 2. Check in virtual env Scripts folder
    # backend/venv/Scripts/ffmpeg.exe
    venv_dir = Path(__file__).resolve().parent.parent / "venv" / "Scripts"
    local_ffmpeg = venv_dir / "ffmpeg.exe"
    if local_ffmpeg.exists():
        return str(local_ffmpeg)

    # 3. Check in project root
    project_root = Path(__file__).resolve().parent.parent.parent
    root_ffmpeg = project_root / "ffmpeg.exe"
    if root_ffmpeg.exists():
        return str(root_ffmpeg)

    # Fallback to plain command
    return "ffmpeg"


def _convert_webm_to_wav(input_bytes: bytes) -> np.ndarray:
    """
    Convert WebM/Opus bytes (from browser MediaRecorder) to WAV using ffmpeg.
    
    Browser MediaRecorder typically outputs WebM/Opus which can't be directly
    read by most audio libraries. We use ffmpeg for reliable conversion.
    """
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp_in:
        tmp_in.write(input_bytes)
        tmp_in_path = tmp_in.name

    tmp_out_path = tmp_in_path.replace(".webm", ".wav")

    ffmpeg_cmd = _get_ffmpeg_cmd()

    try:
        result = subprocess.run(
            [
                ffmpeg_cmd, "-y",
                "-i", tmp_in_path,
                "-ar", str(settings.sample_rate),
                "-ac", "1",                    # mono
                "-acodec", "pcm_s16le",        # 16-bit PCM (universally supported)
                tmp_out_path,
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"[FFmpeg] stderr: {result.stderr[-500:]}")
            raise RuntimeError(f"FFmpeg conversion failed (exit {result.returncode}): {result.stderr[-200:]}")

        audio, sr = sf.read(tmp_out_path, dtype="float32")
        return audio
    finally:
        # Clean up temp files
        Path(tmp_in_path).unlink(missing_ok=True)
        Path(tmp_out_path).unlink(missing_ok=True)


def _load_audio_file(file_path: str) -> np.ndarray:
    """
    Load any audio format (WAV, MP3, M4A, FLAC, OGG) and convert to
    mono float32 at the target sample rate.
    
    Uses torchaudio for format support, falls back to librosa.
    """
    file_path = str(file_path)

    try:
        # Try torchaudio first (handles most formats well)
        waveform, sr = torchaudio.load(file_path)

        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample to target sample rate if needed
        if sr != settings.sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=settings.sample_rate,
            )
            waveform = resampler(waveform)

        audio = waveform.squeeze(0).numpy()

    except Exception:
        # Fallback to librosa (wider format support, slower)
        audio, _ = librosa.load(
            file_path,
            sr=settings.sample_rate,
            mono=True,
            dtype=np.float32,
        )

    return audio.astype(np.float32)


def ingest_uploaded_file(
    file_bytes: bytes,
    filename: str,
    voice_type: str,  # "target" or "source"
) -> AudioBuffer:
    """
    Ingest an uploaded audio file.
    
    Accepts any common audio format. Converts to mono float32 40kHz WAV,
    saves to the appropriate storage directory, and returns an AudioBuffer.
    
    Args:
        file_bytes: Raw bytes of the uploaded file
        filename: Original filename (used for format detection)
        voice_type: "target" or "source" — determines storage directory
        
    Returns:
        AudioBuffer with standardized audio data and metadata
    """
    voice_id = generate_id()

    # Determine output directory
    if voice_type == "target":
        out_dir = settings.targets_dir / voice_id
    else:
        out_dir = settings.sources_dir / voice_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save the original file temporarily for loading
    suffix = Path(filename).suffix.lower() or ".wav"
    temp_path = out_dir / f"original{suffix}"
    temp_path.write_bytes(file_bytes)

    # Load and normalize
    audio = _load_audio_file(str(temp_path))

    # Save normalized WAV
    normalized_path = out_dir / "audio.wav"
    sf.write(str(normalized_path), audio, settings.sample_rate, subtype="FLOAT")

    # Clean up temp original (keep the normalized version)
    if temp_path != normalized_path:
        temp_path.unlink(missing_ok=True)

    duration = len(audio) / settings.sample_rate

    return AudioBuffer(
        id=voice_id,
        audio=audio,
        sample_rate=settings.sample_rate,
        duration=duration,
        path=normalized_path,
        original_filename=filename,
    )


def ingest_recorded_audio(
    audio_chunks: list[bytes],
    voice_type: str,  # "target" or "source"
) -> AudioBuffer:
    """
    Ingest live-recorded audio from browser microphone.
    
    Browser MediaRecorder sends WebM/Opus chunks. We concatenate them,
    convert to WAV via ffmpeg, and normalize to the standard format.
    
    Args:
        audio_chunks: List of binary chunks from WebSocket recording
        voice_type: "target" or "source"
        
    Returns:
        AudioBuffer with standardized audio data and metadata
    """
    voice_id = generate_id()

    # Determine output directory
    if voice_type == "target":
        out_dir = settings.targets_dir / voice_id
    else:
        out_dir = settings.sources_dir / voice_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Concatenate all chunks
    combined_bytes = b"".join(audio_chunks)

    # Convert WebM/Opus to WAV
    audio = _convert_webm_to_wav(combined_bytes)

    # Save normalized WAV
    normalized_path = out_dir / "audio.wav"
    sf.write(str(normalized_path), audio, settings.sample_rate, subtype="FLOAT")

    duration = len(audio) / settings.sample_rate

    return AudioBuffer(
        id=voice_id,
        audio=audio,
        sample_rate=settings.sample_rate,
        duration=duration,
        path=normalized_path,
        original_filename="recording.webm",
    )


def append_recording(
    existing_id: str,
    audio_chunks: list[bytes],
    voice_type: str,
) -> AudioBuffer:
    """
    Append a new recording session to an existing target voice.
    
    Used for building up target voice training data across multiple
    recording sessions (since target voice needs 5-15 minutes of audio).
    
    Args:
        existing_id: The existing voice ID to append to
        audio_chunks: New audio chunks to append
        voice_type: "target" or "source"
        
    Returns:
        Updated AudioBuffer with concatenated audio
    """
    if voice_type == "target":
        out_dir = settings.targets_dir / existing_id
    else:
        out_dir = settings.sources_dir / existing_id

    existing_path = out_dir / "audio.wav"

    # Load existing audio
    existing_audio, _ = sf.read(str(existing_path), dtype="float32")

    # Convert new recording
    new_bytes = b"".join(audio_chunks)
    new_audio = _convert_webm_to_wav(new_bytes)

    # Concatenate
    combined = np.concatenate([existing_audio, new_audio])

    # Save updated WAV
    sf.write(str(existing_path), combined, settings.sample_rate, subtype="FLOAT")

    duration = len(combined) / settings.sample_rate

    return AudioBuffer(
        id=existing_id,
        audio=combined,
        sample_rate=settings.sample_rate,
        duration=duration,
        path=existing_path,
        original_filename="recording_appended.webm",
    )


def load_audio_buffer(voice_id: str, voice_type: str) -> AudioBuffer:
    """
    Load a previously ingested audio buffer from disk by its ID.
    
    Args:
        voice_id: The voice sample ID
        voice_type: "target" or "source"
        
    Returns:
        AudioBuffer loaded from the stored WAV file
    """
    if voice_type == "target":
        audio_path = settings.targets_dir / voice_id / "audio.wav"
    else:
        audio_path = settings.sources_dir / voice_id / "audio.wav"

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found for {voice_type} ID: {voice_id}")

    audio, sr = sf.read(str(audio_path), dtype="float32")
    duration = len(audio) / sr

    return AudioBuffer(
        id=voice_id,
        audio=audio,
        sample_rate=sr,
        duration=duration,
        path=audio_path,
    )
