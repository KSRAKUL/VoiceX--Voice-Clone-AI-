"""
Voice X AI — Application Configuration

Centralizes all settings loaded from environment variables with sensible defaults.
Uses Pydantic Settings for type-safe configuration management.
"""

import os
import torch
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings
from pydantic import field_validator


# Project root is one level above backend/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Ensure backend directory is in sys.path
import sys
backend_path = str(PROJECT_ROOT / "backend")
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)


class Settings(BaseSettings):
    """Application settings loaded from .env file or environment variables."""

    # --- Paths ---
    storage_dir: str = str(PROJECT_ROOT / "backend" / "storage")
    models_dir: str = str(PROJECT_ROOT / "backend" / "models")
    checkpoints_dir: str = str(PROJECT_ROOT / "checkpoints")

    # --- Audio Parameters ---
    sample_rate: int = 40000          # 40kHz for RVC v2 quality
    hubert_sample_rate: int = 16000   # HuBERT operates at 16kHz
    hop_length: int = 400             # Hop length: 40000/400 = 100 Hz (matches RVC v2 40k config)
    win_size: int = 2048              # Window size for STFT

    # --- Training Defaults ---
    default_epochs: int = 50
    batch_size: int = 8
    learning_rate: float = 0.0001
    save_every_epoch: int = 10

    # --- Device ---
    device: str = "auto"

    # --- Server ---
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    frontend_url: str = "http://localhost:5173"
    cors_origins: List[str] = ["http://localhost:5173", "http://localhost:3000"]

    # --- Inference ---
    default_index_rate: float = 0.75
    default_pitch_shift: int = 0

    # --- Audio Constraints ---
    max_upload_size_mb: int = 100
    min_target_duration_sec: float = 10.0   # Minimum target voice audio for training
    chunk_duration_sec: float = 4.0         # Training chunk length
    chunk_overlap_sec: float = 0.5          # Overlap between chunks
    silence_threshold_db: float = -40.0     # Threshold for silence trimming

    class Config:
        env_file = str(PROJECT_ROOT / ".env")
        env_file_encoding = "utf-8"
        case_sensitive = False

    @field_validator("storage_dir", "models_dir", "checkpoints_dir", mode="before")
    @classmethod
    def resolve_to_absolute(cls, v: str) -> str:
        """Convert relative paths from env to absolute relative to PROJECT_ROOT."""
        path = Path(v)
        if not path.is_absolute():
            return str((PROJECT_ROOT / path).resolve())
        return str(path.resolve())

    @field_validator("device", mode="before")
    @classmethod
    def resolve_device(cls, v: str) -> str:
        """Auto-detect the best available device."""
        if v.lower() == "auto":
            if torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        return v.lower()

    @property
    def torch_device(self) -> torch.device:
        """Return a torch.device object for model placement."""
        return torch.device(self.device)

    @property
    def is_gpu(self) -> bool:
        """Check if GPU acceleration is available."""
        return self.device == "cuda"

    # --- Path Helpers ---
    @property
    def targets_dir(self) -> Path:
        return Path(self.storage_dir) / "targets"

    @property
    def sources_dir(self) -> Path:
        return Path(self.storage_dir) / "sources"

    @property
    def outputs_dir(self) -> Path:
        return Path(self.storage_dir) / "outputs"

    @property
    def hubert_path(self) -> Path:
        return Path(self.checkpoints_dir) / "hubert" / "hubert_base.pt"

    @property
    def rmvpe_path(self) -> Path:
        return Path(self.checkpoints_dir) / "rmvpe" / "rmvpe.pt"

    @property
    def pretrained_g_path(self) -> Path:
        return Path(self.checkpoints_dir) / "pretrained_v2" / "f0G40k.pth"

    @property
    def pretrained_d_path(self) -> Path:
        return Path(self.checkpoints_dir) / "pretrained_v2" / "f0D40k.pth"

    def ensure_directories(self):
        """Create all required directories if they don't exist."""
        for dir_path in [
            self.targets_dir,
            self.sources_dir,
            self.outputs_dir,
            Path(self.models_dir),
            Path(self.checkpoints_dir) / "hubert",
            Path(self.checkpoints_dir) / "rmvpe",
            Path(self.checkpoints_dir) / "pretrained_v2",
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)


# Singleton instance — import this across the app
settings = Settings()
