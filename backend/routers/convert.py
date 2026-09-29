"""
Voice X AI — Conversion Router

Handles voice conversion requests: takes a source voice and converts it
into a target voice using the trained RVC model.

POST /api/convert — Convert source voice to target voice
"""

import uuid
import time
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings
from core.audio_ingest import load_audio_buffer
from core.rvc_infer import get_converter
from core.postprocess import postprocess_audio, save_output


router = APIRouter()

# Simple JSON-based history store
HISTORY_FILE = Path(settings.storage_dir) / "history.json"


class ConvertRequest(BaseModel):
    """Voice conversion request body."""
    target_id: str = Field(..., description="ID of the trained target voice")
    source_id: str = Field(..., description="ID of the uploaded/recorded source voice")
    index_rate: Optional[float] = Field(None, ge=0.0, le=1.0, description="FAISS retrieval blend (0.0-1.0, default 0.75)")
    pitch_shift: Optional[int] = Field(None, ge=-24, le=24, description="Pitch shift in semitones (default 0)")


class ConvertResponse(BaseModel):
    """Conversion result."""
    output_id: str
    output_url: str
    duration: float
    target_id: str
    source_id: str
    message: str


@router.post("/convert", response_model=ConvertResponse)
async def convert_voice(request: ConvertRequest):
    """
    Convert your voice into the target voice.
    
    Requires:
    - A trained target voice (upload + train)
    - A source voice (upload or record)
    
    The system preserves your words, timing, and intonation —
    only the voice timbre/identity changes.
    
    Returns a URL to the converted audio file for playback/download.
    """
    target_id = request.target_id
    source_id = request.source_id

    # Verify target model exists
    model_path = Path(settings.models_dir) / f"{target_id}.pth"
    if not model_path.exists():
        raise HTTPException(
            404,
            f"No trained model found for target '{target_id}'. "
            f"Train the target voice first: POST /api/train/{target_id}",
        )

    # Verify source audio exists
    try:
        source_buffer = load_audio_buffer(source_id, "source")
    except FileNotFoundError:
        raise HTTPException(
            404,
            f"Source voice '{source_id}' not found. Upload or record your voice first.",
        )

    try:
        # Get the voice converter
        converter = get_converter()

        # Run conversion
        converted_audio = converter.convert(
            source_audio=source_buffer.audio,
            source_sr=source_buffer.sample_rate,
            target_id=target_id,
            index_rate=request.index_rate,
            pitch_shift=request.pitch_shift,
        )

        # Post-process
        converted_audio = postprocess_audio(converted_audio, settings.sample_rate)

        # Save output
        output_id = uuid.uuid4().hex[:12]
        output_dir = settings.outputs_dir / output_id
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = save_output(
            converted_audio,
            settings.sample_rate,
            str(output_dir / "converted.wav"),
        )

        duration = len(converted_audio) / settings.sample_rate

        # Build public URL for audio playback
        relative_path = Path(output_path).relative_to(Path(settings.storage_dir))
        output_url = f"/audio/{relative_path.as_posix()}"

        # Save to history
        _save_history_entry({
            "output_id": output_id,
            "target_id": target_id,
            "source_id": source_id,
            "output_url": output_url,
            "duration": round(duration, 2),
            "index_rate": request.index_rate or settings.default_index_rate,
            "pitch_shift": request.pitch_shift or 0,
            "timestamp": time.time(),
        })

        return ConvertResponse(
            output_id=output_id,
            output_url=output_url,
            duration=round(duration, 2),
            target_id=target_id,
            source_id=source_id,
            message=f"Voice conversion complete! Duration: {duration:.1f}s",
        )

    except Exception as e:
        raise HTTPException(500, f"Conversion failed: {str(e)}")


def _save_history_entry(entry: dict):
    """Append a conversion entry to the history JSON file."""
    history = []
    if HISTORY_FILE.exists():
        try:
            history = json.loads(HISTORY_FILE.read_text())
        except (json.JSONDecodeError, Exception):
            history = []

    history.insert(0, entry)  # Most recent first

    # Keep last 100 entries
    history = history[:100]

    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(history, indent=2))
