"""
Voice X AI — History Router

Provides access to past voice conversion jobs.

GET /api/history — List past conversions with metadata
"""

import json
from pathlib import Path
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings


router = APIRouter()

HISTORY_FILE = Path(settings.storage_dir) / "history.json"


class HistoryEntry(BaseModel):
    """A single conversion history entry."""
    output_id: str
    target_id: str
    source_id: str
    output_url: str
    duration: float
    index_rate: float
    pitch_shift: int
    timestamp: float


class HistoryResponse(BaseModel):
    """History listing response."""
    entries: List[HistoryEntry]
    total: int


@router.get("/history", response_model=HistoryResponse)
async def get_history(limit: int = 50, offset: int = 0):
    """
    List past voice conversions.
    
    Returns the most recent conversions with metadata including
    target voice used, duration, and output audio URL.
    
    Query params:
        limit: Maximum entries to return (default 50)
        offset: Number of entries to skip (for pagination)
    """
    history = []

    if HISTORY_FILE.exists():
        try:
            all_entries = json.loads(HISTORY_FILE.read_text())
            history = all_entries[offset:offset + limit]
        except (json.JSONDecodeError, Exception):
            history = []

    entries = []
    for entry in history:
        try:
            entries.append(HistoryEntry(**entry))
        except Exception:
            continue  # Skip malformed entries

    return HistoryResponse(
        entries=entries,
        total=len(entries),
    )
