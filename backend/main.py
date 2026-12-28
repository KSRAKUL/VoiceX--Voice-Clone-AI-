"""Voice X AI: FastAPI application entrypoint.

Run from the backend directory with `python -m uvicorn main:app --port 8765`.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from config import settings
from core.converter import ModelMissingError, converter
from core.library import conversions as conversion_library
from core.library import voices as voice_library
from routers import conversions, voices

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     [%(name)s] %(message)s")
log = logging.getLogger("voicex")

VERSION = "2.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        converter.load()  # so that the first conversion is fast too
    except ModelMissingError as error:
        log.warning("%s", error)
    yield


app = FastAPI(
    title="Voice X AI",
    description="Say anything in another voice. No training needed.",
    version=VERSION,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(voices.router, prefix="/api")
app.include_router(conversions.router, prefix="/api")

for library in (voice_library, conversion_library):
    library.root.mkdir(parents=True, exist_ok=True)
    app.mount(f"/audio/{library.name}", StaticFiles(directory=library.root), name=library.name)


@app.exception_handler(ModelMissingError)
def model_missing(request: Request, error: ModelMissingError):
    return JSONResponse({"detail": str(error)}, status_code=503)


@app.get("/api/health", tags=["System"])
def health():
    return {
        "status": "healthy",
        "version": VERSION,
        "device": settings.device,
        "model_ready": settings.model_path.exists(),
    }
