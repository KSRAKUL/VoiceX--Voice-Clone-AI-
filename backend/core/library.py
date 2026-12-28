"""On-disk collections of saved voices and past conversions.

Every item is a folder named after its ID, holding `meta.json` and the item's audio.
"""

import re
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from config import settings

_ID = re.compile(r"[0-9a-f]{12}")


class Item(BaseModel):
    id: str
    name: str
    duration: float
    created_at: float


class Voice(Item):
    """A saved target voice. Files: reference.wav, embedding.npy."""

    audio_url: str


class Conversion(Item):
    """A finished conversion. Files: original.wav, converted.wav."""

    voice_name: str
    pitch: float
    strength: float
    original_url: str
    audio_url: str


T = TypeVar("T", bound=Item)


class Library(Generic[T]):
    def __init__(self, name: str, model: type[T]):
        self.name = name
        self.model = model
        self.root = settings.storage_dir / name

    def list(self) -> list[T]:
        """All items, newest first."""
        items = (self._read(folder) for folder in self.root.iterdir() if folder.is_dir())
        return sorted(filter(None, items), key=lambda item: item.created_at, reverse=True)

    def get(self, item_id: str) -> T | None:
        # IDs come from requests, so check them before using them in a path.
        return self._read(self.folder(item_id)) if _ID.fullmatch(item_id) else None

    def add(self, write_files: Callable[[Path], None], audio: dict[str, str], **fields) -> T:
        """Create an item. `audio` maps URL fields to file names.

        The metadata is written last, so a failed or interrupted write never shows up.
        """
        item_id = uuid.uuid4().hex[:12]
        folder = self.folder(item_id)
        folder.mkdir(parents=True)
        try:
            write_files(folder)
            urls = {key: f"/audio/{self.name}/{item_id}/{file}" for key, file in audio.items()}
            item = self.model(id=item_id, created_at=time.time(), **urls, **fields)
            (folder / "meta.json").write_text(item.model_dump_json(indent=2), encoding="utf-8")
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return item

    def delete(self, item_id: str) -> bool:
        if self.get(item_id) is None:
            return False
        shutil.rmtree(self.folder(item_id))
        return True

    def folder(self, item_id: str) -> Path:
        return self.root / item_id

    def _read(self, folder: Path) -> T | None:
        try:
            return self.model.model_validate_json((folder / "meta.json").read_bytes())
        except (FileNotFoundError, ValidationError):
            return None


voices = Library("voices", Voice)
conversions = Library("conversions", Conversion)
