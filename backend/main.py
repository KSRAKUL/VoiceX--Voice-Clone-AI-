"""
Voice X AI — FastAPI Application Entrypoint

Main application server providing:
- REST endpoints for file upload, training, conversion, and history
- WebSocket endpoints for live microphone recording
- Static file serving for audio playback
- CORS middleware for frontend communication
- Model preloading on startup for reduced latency
"""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

# Ensure backend directory is in path
sys.path.insert(0, str(Path(__file__).parent))

from config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    
    Startup: Create directories, optionally preload models.
    Shutdown: Clean up resources.
    """
    # --- Startup ---
    print("=" * 60)
    print("  Voice X AI — Starting up...")
    print(f"  Device: {settings.device}")
    print(f"  Sample rate: {settings.sample_rate} Hz")
    print(f"  Storage: {settings.storage_dir}")
    print("=" * 60)

    # Ensure all required directories exist
    settings.ensure_directories()

    # Verify checkpoint availability (warn, don't crash)
    if not settings.hubert_path.exists():
        print("  ⚠ HuBERT checkpoint not found — run: python scripts/download_models.py")
    if not settings.rmvpe_path.exists():
        print("  ⚠ RMVPE checkpoint not found — run: python scripts/download_models.py")
    if not settings.pretrained_g_path.exists():
        print("  ⚠ RVC pretrained weights not found — run: python scripts/download_models.py")

    print("\n  ✓ Voice X AI ready!")
    print(f"  API docs: http://localhost:{settings.backend_port}/docs\n")

    yield

    # --- Shutdown ---
    print("\n  Voice X AI shutting down...")
    # Clean up any loaded models
    from core.rvc_infer import _converter
    if _converter is not None:
        _converter.unload()


# Create FastAPI app
app = FastAPI(
    title="Voice X AI",
    description="AI Voice Conversion System — Convert your voice into any target voice",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve stored audio files for playback/download
storage_path = Path(settings.storage_dir)
storage_path.mkdir(parents=True, exist_ok=True)
app.mount("/audio", StaticFiles(directory=str(storage_path)), name="audio")

# --- Register Routers ---
from routers.upload import router as upload_router
from routers.record import router as record_router
from routers.train import router as train_router
from routers.convert import router as convert_router
from routers.history import router as history_router

app.include_router(upload_router, prefix="/api", tags=["Upload"])
app.include_router(record_router, prefix="/api", tags=["Recording"])
app.include_router(train_router, prefix="/api", tags=["Training"])
app.include_router(convert_router, prefix="/api", tags=["Conversion"])
app.include_router(history_router, prefix="/api", tags=["History"])


# --- Health Check ---
@app.get("/api/health", tags=["System"])
async def health_check():
    """System health check endpoint."""
    import torch

    return {
        "status": "healthy",
        "device": settings.device,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "checkpoints": {
            "hubert": settings.hubert_path.exists(),
            "rmvpe": settings.rmvpe_path.exists(),
            "pretrained_g": settings.pretrained_g_path.exists(),
            "pretrained_d": settings.pretrained_d_path.exists(),
        },
    }


# --- Root ---
@app.get("/", tags=["System"])
async def root():
    return {
        "name": "Voice X AI",
        "version": "1.0.0",
        "description": "AI Voice Conversion System",
        "docs": "/docs",
    }
