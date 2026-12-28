import subprocess

import imageio_ffmpeg
import numpy as np
import parselmouth
import pytest

from core.audio.codec import AudioError, decode
from core.audio.effects import normalize_loudness, shift_pitch, trim_silence
from core.converter import MAX_SEGMENT, find_cuts
from core.openvoice.network import SAMPLE_RATE
from tests.helpers import as_file, voice_like


@pytest.mark.parametrize("fmt", ["WAV", "FLAC", "OGG", "MP3"])
def test_decode_native_formats(fmt):
    audio = decode(as_file(voice_like(1), fmt=fmt))
    assert audio.dtype == np.float32
    assert len(audio) / SAMPLE_RATE == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("ext, codec", [("m4a", "aac"), ("webm", "libopus")])
def test_decode_ffmpeg_formats(tmp_path, ext, codec):
    source, output = tmp_path / "in.wav", tmp_path / f"out.{ext}"
    source.write_bytes(as_file(voice_like(1)))
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-v", "error", "-i", source, "-c:a", codec, output], check=True)
    assert len(decode(output.read_bytes())) / SAMPLE_RATE == pytest.approx(1, abs=0.1)


def test_decode_mixes_stereo_to_mono():
    assert decode(as_file(np.stack([voice_like(1)] * 2, axis=1))).ndim == 1


@pytest.mark.parametrize(
    "data", [b"", b"not audio", as_file(np.zeros(44100))], ids=["empty", "garbage", "silent"]
)
def test_decode_rejects_unusable_audio(data):
    with pytest.raises(AudioError):
        decode(data)


def test_trim_silence_keeps_only_the_speech():
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    speech = voice_like(1, rate=SAMPLE_RATE)
    trimmed = trim_silence(np.concatenate([silence, speech, silence]))
    assert len(trimmed) / SAMPLE_RATE == pytest.approx(1, abs=0.1)


def test_normalize_never_clips():
    audio = voice_like(2, rate=SAMPLE_RATE) * 0.01
    audio[1000] = 0.5
    assert np.abs(normalize_loudness(audio)).max() <= 0.991


def test_shift_pitch_moves_pitch_and_keeps_length():
    audio = voice_like(1, f0=150, rate=SAMPLE_RATE)
    shifted = shift_pitch(audio, 12)
    pitch = parselmouth.Sound(shifted.astype(float), SAMPLE_RATE).to_pitch()
    f0 = pitch.selected_array["frequency"]
    assert np.median(f0[f0 > 0]) == pytest.approx(300, rel=0.05)
    assert len(shifted) == pytest.approx(len(audio), abs=2)


def test_find_cuts_prefers_silence():
    audio = np.ones(MAX_SEGMENT * 2, dtype=np.float32)
    quiet = MAX_SEGMENT - SAMPLE_RATE
    audio[quiet:quiet + SAMPLE_RATE // 4] = 0
    cuts = find_cuts(audio)
    assert cuts[0] == 0 and cuts[-1] == len(audio)
    assert quiet <= cuts[1] <= quiet + SAMPLE_RATE // 4
    assert max(np.diff(cuts)) <= MAX_SEGMENT
