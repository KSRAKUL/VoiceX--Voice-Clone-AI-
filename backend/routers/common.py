"""Helpers shared by the routers."""

from pathlib import PurePath

import numpy as np
from fastapi import HTTPException, UploadFile

from config import settings
from core.audio.codec import AudioError, decode


def read_audio(file: UploadFile) -> np.ndarray:
    """Decode an upload, turning problems into errors the user can act on."""
    if (file.size or 0) > settings.max_upload_size_mb * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {settings.max_upload_size_mb} MB.")
    try:
        return decode(file.file.read())
    except AudioError as error:
        raise HTTPException(422, str(error)) from error


def display_name(name: str, file: UploadFile, fallback: str) -> str:
    """The given name, or else the file's name without its extension."""
    return (name.strip() or PurePath(file.filename or "").stem or fallback)[:60]
