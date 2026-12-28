"""Read any common audio format, and write WAV files."""

import io
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

from core.openvoice.network import SAMPLE_RATE

SILENCE_PEAK = 1e-3


class AudioError(ValueError):
    """The audio cannot be used. The message is written for the user."""


def decode(data: bytes) -> np.ndarray:
    """Decode a file's bytes to mono float32 at the model's sample rate."""
    try:
        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        audio = AF.resample(torch.from_numpy(audio.mean(axis=1)), rate, SAMPLE_RATE).numpy()
    except sf.LibsndfileError:
        # M4A, AAC and the browser's WebM recordings are not supported by libsndfile.
        audio = _decode_with_ffmpeg(data)

    audio = np.nan_to_num(audio)
    if audio.size == 0 or np.abs(audio).max() < SILENCE_PEAK:
        raise AudioError("This audio is silent. Check your microphone or pick another file.")
    return audio


def _decode_with_ffmpeg(data: bytes) -> np.ndarray:
    # MP4 containers need a seekable file, so the data cannot be piped in.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "input"
        path.write_bytes(data)
        result = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path),
                "-vn", "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "f32le", "pipe:1",
            ],
            capture_output=True,
        )
    if result.returncode != 0:
        raise AudioError("This file could not be read as audio.")
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def write_wav(path: Path, audio: np.ndarray, comment: str = "") -> None:
    with sf.SoundFile(path, "w", SAMPLE_RATE, channels=1, subtype="PCM_16") as file:
        if comment:
            file.comment = comment
        file.write(audio)
