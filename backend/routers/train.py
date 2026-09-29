"""
Voice X AI — Training Router

Manages RVC model fine-tuning jobs for target voices.

POST /api/train/{target_id}        — Start training job
GET  /api/train/{target_id}/status — Poll training progress
"""

from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings
from core.rvc_train import start_training_async, get_training_progress, TrainingStatus


router = APIRouter()


class TrainRequest(BaseModel):
    """Optional training parameters (all have defaults)."""
    epochs: Optional[int] = Field(None, ge=10, le=2000, description="Number of training epochs (default: 300)")
    batch_size: Optional[int] = Field(None, ge=1, le=64, description="Batch size (default: 8)")
    learning_rate: Optional[float] = Field(None, gt=0, lt=0.1, description="Learning rate (default: 0.0001)")


class TrainResponse(BaseModel):
    """Response for training start."""
    target_id: str
    status: str
    total_epochs: int
    message: str


class TrainStatusResponse(BaseModel):
    model_config = {'protected_namespaces': ()}
    """Response for training status poll."""
    target_id: str
    status: str
    current_epoch: int
    total_epochs: int
    loss_g: float
    loss_d: float
    elapsed_seconds: float
    eta_seconds: float
    error_message: str
    model_path: str


@router.post("/train/{target_id}", response_model=TrainResponse)
async def start_training(target_id: str, request: TrainRequest = TrainRequest()):
    """
    Start fine-tuning an RVC v2 model on the target voice.
    
    Requires a target voice that has been uploaded or recorded first.
    Training runs in a background thread — poll the status endpoint
    to track progress.
    
    Recommended: 200-300 epochs for best quality without overtraining.
    """
    # Check that target audio exists
    target_dir = settings.targets_dir / target_id
    if not target_dir.exists():
        raise HTTPException(
            404,
            f"Target voice '{target_id}' not found. Upload or record a target voice first.",
        )

    # Check for chunk files
    chunks_dir = target_dir / "chunks"
    if not chunks_dir.exists():
        raise HTTPException(
            400,
            f"No preprocessed chunks found for target '{target_id}'. "
            f"The target audio may not have been preprocessed correctly.",
        )

    chunk_paths = sorted(chunks_dir.glob("*.wav"))
    if not chunk_paths:
        raise HTTPException(
            400,
            f"No training chunks found for target '{target_id}'. "
            f"Ensure the uploaded audio is long enough (minimum ~10 seconds).",
        )

    # Check if already training
    existing = get_training_progress(target_id)
    if existing and existing.status == TrainingStatus.TRAINING:
        raise HTTPException(
            409,
            f"Training already in progress for '{target_id}'. "
            f"Epoch {existing.current_epoch}/{existing.total_epochs}.",
        )

    # Determine epochs
    epochs = request.epochs or settings.default_epochs
    batch_size = request.batch_size or settings.batch_size

    # Start training in background thread
    progress = start_training_async(
        target_id=target_id,
        chunk_paths=chunk_paths,
        epochs=epochs,
        batch_size=batch_size,
    )

    return TrainResponse(
        target_id=target_id,
        status=progress.status.value,
        total_epochs=epochs,
        message=f"Training started for '{target_id}' — {len(chunk_paths)} chunks, "
                f"{epochs} epochs. Poll /api/train/{target_id}/status for progress.",
    )


@router.get("/train/{target_id}/status", response_model=TrainStatusResponse)
async def training_status(target_id: str):
    """
    Poll the current training progress for a target voice.
    
    Returns current epoch, losses, elapsed time, and estimated time remaining.
    
    Status progression:
    queued → preprocessing → extracting_features → training → building_index → completed
    
    If status is 'failed', check error_message for details.
    """
    progress = get_training_progress(target_id)

    if progress is None:
        # Check if a trained model already exists
        model_path = Path(settings.models_dir) / f"{target_id}.pth"
        if model_path.exists():
            return TrainStatusResponse(
                target_id=target_id,
                status="completed",
                current_epoch=0,
                total_epochs=0,
                loss_g=0.0,
                loss_d=0.0,
                elapsed_seconds=0.0,
                eta_seconds=0.0,
                error_message="",
                model_path=str(model_path),
            )

        raise HTTPException(
            404,
            f"No training job found for '{target_id}'. "
            f"Start training via POST /api/train/{target_id}",
        )

    data = progress.to_dict()
    return TrainStatusResponse(**data)
