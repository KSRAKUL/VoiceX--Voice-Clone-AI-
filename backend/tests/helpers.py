import io

import numpy as np
import soundfile as sf


def voice_like(seconds: float, f0: float = 150, rate: int = 44100) -> np.ndarray:
    """A buzzy, syllable-shaped tone: enough like speech for the signal processing."""
    t = np.arange(int(seconds * rate)) / rate
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
    return (0.2 * tone * (0.55 + 0.45 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def as_file(audio: np.ndarray, rate: int = 44100, fmt: str = "WAV") -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format=fmt)
    return buffer.getvalue()
