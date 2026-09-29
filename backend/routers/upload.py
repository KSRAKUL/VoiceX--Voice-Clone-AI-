"""
Voice X AI — File Upload Router

Handles audio file uploads for both target and source voices.
Accepts WAV, MP3, M4A, FLAC, OGG formats up to 100MB.

POST /api/upload-target — Upload target voice audio file(s)
POST /api/upload-source — Upload source voice audio file
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings
from core.audio_ingest import ingest_uploaded_file
from core.preprocessing import preprocess_for_training, preprocess_for_inference


router = APIRouter()

# Allowed audio MIME types
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".wma", ".aac", ".webm"}
MAX_FILE_SIZE = settings.max_upload_size_mb * 1024 * 1024  # Convert MB to bytes


class UploadResponse(BaseModel):
    """Response for successful audio upload."""
    id: str
    duration: float
    sample_rate: int
    message: str


def _validate_audio_file(file: UploadFile):
    """Validate uploaded file type and name."""
    if file.filename is None:
        raise HTTPException(400, "No filename provided")

    ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file format: {ext}. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )


@router.post("/upload-target", response_model=UploadResponse)
async def upload_target(file: UploadFile = File(...)):
    """
    Upload a target voice audio file.
    
    The target voice is what your speech will be converted into.
    For best results, provide 5-15 minutes of clean speech.
    
    Accepts: WAV, MP3, M4A, FLAC, OGG (max 100MB)
    
    Returns a `target_id` used for training and conversion.
    """
    _validate_audio_file(file)

    # Read file bytes
    file_bytes = await file.read()
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(413, f"File too large. Maximum: {settings.max_upload_size_mb}MB")

    try:
        # Ingest: normalize to standard format (mono, float32, 40kHz WAV)
        audio_buffer = ingest_uploaded_file(file_bytes, file.filename, "target")

        # Preprocess for training: trim, denoise, normalize, chunk
        chunks_dir = audio_buffer.path.parent
        chunk_paths = preprocess_for_training(
            audio_buffer.audio,
            audio_buffer.sample_rate,
            chunks_dir,
        )

        return UploadResponse(
            id=audio_buffer.id,
            duration=audio_buffer.duration,
            sample_rate=audio_buffer.sample_rate,
            message=f"Target voice uploaded successfully. "
                    f"Duration: {audio_buffer.duration:.1f}s, "
                    f"Chunks: {len(chunk_paths)}. "
                    f"Ready for training.",
        )

    except Exception as e:
        raise HTTPException(500, f"Failed to process audio: {str(e)}")


@router.post("/upload-source", response_model=UploadResponse)
async def upload_source(file: UploadFile = File(...)):
    """
    Upload your own voice audio file (source voice).
    
    This is the speech you want to convert into the target voice.
    Can be any length — even a few seconds works for conversion.
    
    Accepts: WAV, MP3, M4A, FLAC, OGG (max 100MB)
    
    Returns a `source_id` used for conversion.
    """
    _validate_audio_file(file)

    file_bytes = await file.read()
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(413, f"File too large. Maximum: {settings.max_upload_size_mb}MB")

    try:
        # Ingest: normalize to standard format
        audio_buffer = ingest_uploaded_file(file_bytes, file.filename, "source")

        # Preprocess for inference (lighter — no chunking)
        preprocessed = preprocess_for_inference(
            audio_buffer.audio,
            audio_buffer.sample_rate,
        )

        # Save preprocessed version
        import soundfile as sf
        sf.write(
            str(audio_buffer.path),
            preprocessed,
            audio_buffer.sample_rate,
            subtype="FLOAT",
        )

        return UploadResponse(
            id=audio_buffer.id,
            duration=audio_buffer.duration,
            sample_rate=audio_buffer.sample_rate,
            message=f"Source voice uploaded successfully. "
                    f"Duration: {audio_buffer.duration:.1f}s. "
                    f"Ready for conversion.",
        )

    except Exception as e:
        raise HTTPException(500, f"Failed to process audio: {str(e)}")
