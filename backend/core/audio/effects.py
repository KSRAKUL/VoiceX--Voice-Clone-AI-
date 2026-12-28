"""Audio clean-up and pitch steps. All work on mono float32 at the model's sample rate."""

import numpy as np
import parselmouth
import pyloudnorm as pyln
from parselmouth.praat import call as praat

from core.openvoice.network import SAMPLE_RATE

TARGET_LUFS = -16.0
PEAK_LIMIT = 0.99
FRAME = 512
PITCH_RANGE = (60, 600)  # Hz, covers low male to high female and child voices


def trim_silence(audio: np.ndarray, threshold_db: float = 40) -> np.ndarray:
    """Remove leading and trailing audio more than `threshold_db` below the loudest part."""
    frames = np.pad(audio, (0, -len(audio) % FRAME)).reshape(-1, FRAME)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    loud = np.flatnonzero(rms > rms.max() * 10 ** (-threshold_db / 20))
    if loud.size == 0:
        return audio
    return audio[loud[0] * FRAME:(loud[-1] + 1) * FRAME]


def reduce_noise(audio: np.ndarray) -> np.ndarray:
    """Suppress steady background noise such as fans and hum."""
    import noisereduce  # slow import, rarely needed

    cleaned = noisereduce.reduce_noise(
        y=audio, sr=SAMPLE_RATE, stationary=True, prop_decrease=0.8
    )
    return cleaned.astype(np.float32)


def normalize_loudness(audio: np.ndarray) -> np.ndarray:
    """Bring audio to a standard loudness, backing off rather than clipping peaks."""
    peak = float(np.abs(audio).max())
    meter = pyln.Meter(SAMPLE_RATE)
    if peak == 0 or len(audio) <= meter.block_size * SAMPLE_RATE:
        return audio  # silent, or too short to measure
    loudness = meter.integrated_loudness(audio)
    if not np.isfinite(loudness):
        return audio
    gain = 10 ** ((TARGET_LUFS - loudness) / 20)
    return (audio * min(gain, PEAK_LIMIT / peak)).astype(np.float32)


def shift_pitch(audio: np.ndarray, semitones: float) -> np.ndarray:
    """Change pitch but not speed, using PSOLA, which suits speech."""
    if semitones == 0:
        return audio
    sound = parselmouth.Sound(audio.astype(np.float64), SAMPLE_RATE)
    manipulation = praat(sound, "To Manipulation", 0.01, *PITCH_RANGE)
    pitch = praat(manipulation, "Extract pitch tier")
    if praat(pitch, "Get number of points") == 0:
        return audio  # nothing voiced
    praat(pitch, "Multiply frequencies", sound.xmin, sound.xmax, 2 ** (semitones / 12))
    praat([pitch, manipulation], "Replace pitch tier")
    shifted = praat(manipulation, "Get resynthesis (overlap-add)").values[0]
    return shifted.astype(np.float32)
