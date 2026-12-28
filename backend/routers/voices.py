"""Saved target voices: /api/voices."""

import numpy as np
from fastapi import APIRouter, Form, HTTPException, UploadFile

from config import settings
from core.audio.codec import write_wav
from core.audio.effects import normalize_loudness, trim_silence
from core.converter import converter
from core.library import Voice, voices
from core.openvoice.network import SAMPLE_RATE
from routers.common import display_name, read_audio

router = APIRouter(prefix="/voices", tags=["Voices"])


@router.get("", response_model=list[Voice])
def list_voices():
    return voices.list()


@router.post("", response_model=Voice, status_code=201)
def add_voice(file: UploadFile, name: str = Form("")):
    """Save a target voice from a short sample. Ready to use at once, no training."""
    audio = normalize_loudness(trim_silence(read_audio(file)))
    duration = len(audio) / SAMPLE_RATE
    if duration < settings.min_reference_sec:
        raise HTTPException(
            422,
            f"The sample has only {duration:.1f}s of speech. "
            f"Use at least {settings.min_reference_sec:.0f}s, ideally 10 to 30s.",
        )
    embedding = converter.embed(audio)

    def write_files(folder):
        write_wav(folder / "reference.wav", audio)
        np.save(folder / "embedding.npy", embedding)

    return voices.add(
        write_files,
        audio={"audio_url": "reference.wav"},
        name=display_name(name, file, "My voice"),
        duration=round(duration, 2),
    )


@router.delete("/{voice_id}", status_code=204)
def delete_voice(voice_id: str):
    if not voices.delete(voice_id):
        raise HTTPException(404, "This voice no longer exists.")
