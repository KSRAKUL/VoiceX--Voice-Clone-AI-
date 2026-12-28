"""End-to-end API tests. The ones that convert need the downloaded model."""

import io

import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from config import settings
from main import app
from tests.helpers import as_file, voice_like

needs_model = pytest.mark.skipif(not settings.model_path.exists(), reason="model not downloaded")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        yield client


def upload(seconds, name="clip.wav", **kwargs):
    return {"file": (name, as_file(voice_like(seconds, **kwargs)))}


@needs_model
def test_full_workflow(client):
    voice = client.post("/api/voices", files=upload(5, f0=220), data={"name": "Ada"})
    assert voice.status_code == 201
    voice = voice.json()
    assert voice["name"] == "Ada"
    assert [v["id"] for v in client.get("/api/voices").json()] == [voice["id"]]

    # 25 s also covers the split into segments.
    result = client.post(
        "/api/conversions",
        files=upload(25, name="hello.wav"),
        data={"voice_id": voice["id"], "pitch": 2, "strength": 0.9, "denoise": True},
    )
    assert result.status_code == 201
    result = result.json()
    assert (result["name"], result["voice_name"]) == ("hello", "Ada")
    for url in (result["audio_url"], result["original_url"]):
        info = sf.info(io.BytesIO(client.get(url).content))
        assert info.duration == pytest.approx(25, abs=0.01)

    # History outlives the voice it was made with.
    assert client.delete(f"/api/voices/{voice['id']}").status_code == 204
    assert [c["id"] for c in client.get("/api/conversions").json()] == [result["id"]]
    assert client.delete(f"/api/conversions/{result['id']}").status_code == 204
    assert client.get(result["audio_url"]).status_code == 404


def test_voice_sample_too_short(client):
    response = client.post("/api/voices", files=upload(1))
    assert response.status_code == 422
    assert "at least" in response.json()["detail"]


def test_unreadable_file(client):
    response = client.post("/api/voices", files={"file": ("notes.mp3", b"not audio")})
    assert response.status_code == 422


@pytest.mark.parametrize("voice_id", ["000000000000", "../../secret", "..\\voices"])
def test_unknown_or_unsafe_voice_id(client, voice_id):
    data = {"voice_id": voice_id}
    assert client.post("/api/conversions", files=upload(1), data=data).status_code == 404


def test_delete_unknown_items(client):
    assert client.delete("/api/voices/000000000000").status_code == 404
    assert client.delete("/api/conversions/..%5Cvoices").status_code == 404
