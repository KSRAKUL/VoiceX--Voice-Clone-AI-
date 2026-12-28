"""Voice conversions and their history: /api/conversions."""

import numpy as np
from fastapi import APIRouter, Form, HTTPException, UploadFile

from config import settings
from core.audio.codec import write_wav
from core.audio.effects import normalize_loudness, reduce_noise, shift_pitch
from core.converter import converter
from core.library import Conversion, conversions, voices
from core.openvoice.network import SAMPLE_RATE
from routers.common import display_name, read_audio

router = APIRouter(prefix="/conversions", tags=["Conversions"])

MIN_SPEECH_SEC = 0.5


@router.get("", response_model=list[Conversion])
def list_conversions():
    return conversions.list()


@router.post("", response_model=Conversion, status_code=201)
def convert(
    file: UploadFile,
    voice_id: str = Form(),
    pitch: float = Form(0, ge=-12, le=12, description="Semitones"),
    strength: float = Form(1, ge=0, le=1, description="0 keeps your voice, 1 is the target"),
    denoise: bool = Form(False),
):
    """Convert speech into a saved voice. Words, timing and expression are kept."""
    voice = voices.get(voice_id)
    if voice is None:
        raise HTTPException(404, "This voice no longer exists. Choose another one.")

    original = read_audio(file)
    duration = len(original) / SAMPLE_RATE
    if duration < MIN_SPEECH_SEC:
        raise HTTPException(422, "The recording is too short to convert.")
    if duration > settings.max_speech_minutes * 60:
        raise HTTPException(
            422, f"The recording is longer than {settings.max_speech_minutes:g} minutes."
        )

    original = normalize_loudness(reduce_noise(original) if denoise else original)
    target = np.load(voices.folder(voice.id) / "embedding.npy")
    converted = converter.convert(original, target, strength)
    converted = normalize_loudness(shift_pitch(converted, pitch))

    def write_files(folder):
        write_wav(folder / "original.wav", original)
        write_wav(folder / "converted.wav", converted, comment="AI-converted with Voice X AI")

    return conversions.add(
        write_files,
        audio={"original_url": "original.wav", "audio_url": "converted.wav"},
        name=display_name("", file, "Recording"),
        duration=round(duration, 2),
        voice_name=voice.name,
        pitch=pitch,
        strength=strength,
    )


@router.delete("/{conversion_id}", status_code=204)
def delete_conversion(conversion_id: str):
    if not conversions.delete(conversion_id):
        raise HTTPException(404, "This conversion no longer exists.")
