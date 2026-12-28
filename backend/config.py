"""Application settings, loaded from environment variables or the root `.env` file."""

from pathlib import Path

import torch
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Relative paths are resolved against the project root.
    storage_dir: Path = PROJECT_ROOT / "backend" / "storage"
    checkpoints_dir: Path = PROJECT_ROOT / "checkpoints"

    max_upload_size_mb: int = 100
    max_speech_minutes: float = 10
    min_reference_sec: float = 3  # shorter samples do not describe a voice reliably
    max_reference_sec: float = 60  # more adds time but no accuracy

    device: str = "auto"  # auto, cpu or cuda
    cors_origins: list[str] = ["http://localhost:5180", "http://127.0.0.1:5180"]

    @field_validator("storage_dir", "checkpoints_dir")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        return (PROJECT_ROOT / value).resolve()

    @field_validator("device")
    @classmethod
    def _resolve_device(cls, value: str) -> str:
        value = value.lower()
        if value == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return value

    @property
    def model_path(self) -> Path:
        return self.checkpoints_dir / "openvoice" / "converter_v2.pth"


settings = Settings()
