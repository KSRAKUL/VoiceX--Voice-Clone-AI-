import pytest
import numpy as np
import soundfile as sf
import tempfile
from pathlib import Path
from core.audio_ingest import ingest_uploaded_file, ingest_recorded_audio
from config import settings

def test_settings_auto_device():
    assert settings.device in ["cpu", "cuda"]

def test_ingest_uploaded_file():
    # Create a dummy WAV file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        # Create a simple 1 second sine wave at 44100Hz
        sr = 44100
        t = np.linspace(0, 1, sr, endpoint=False)
        x = 0.5 * np.sin(2 * np.pi * 440 * t)
        sf.write(tmp.name, x, sr, format='WAV', subtype='PCM_16')
        
    try:
        # Load the bytes
        file_bytes = tmp_path.read_bytes()
        
        # Ingest it as target
        buffer = ingest_uploaded_file(file_bytes, "test.wav", "target")
        
        assert buffer.id is not None
        assert buffer.sample_rate == settings.sample_rate  # 40000
        assert np.isclose(buffer.duration, 1.0, atol=0.1)
        assert buffer.path.exists()
        
    finally:
        # Clean up
        tmp_path.unlink()
        # Clean up target output dir if created
        if 'buffer' in locals() and buffer.path.exists():
            buffer.path.unlink()
            buffer.path.parent.rmdir()
