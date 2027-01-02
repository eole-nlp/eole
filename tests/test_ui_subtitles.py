import json
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from eole.server import media_fetch, ui_subtitles
from eole.server.ui_runtime import Workspace


@pytest.fixture
def client():
    app = FastAPI()
    model = SimpleNamespace(
        loaded=True,
        engine=SimpleNamespace(config=SimpleNamespace(data_type="audio"), predictor=SimpleNamespace(sample_rate=16000)),
        infer_async=AsyncMock(),
    )
    model.infer_async.return_value = (None, [[json.dumps([dict(start=0, end=0.5, text="Hello")])]])
    ui_subtitles.register_subtitles(app, SimpleNamespace(models={"asr": model}), Workspace())
    with TestClient(app) as session:
        yield session


def test_untrusted_media(client, monkeypatch):
    monkeypatch.delenv("EOLE_MEDIA_URLS", raising=False)
    assert client.post("/ui/subtitles/import").status_code == 403
    monkeypatch.setattr(ui_subtitles, "LIMIT", 3)
    assert client.post("/ui/subtitles/transcribe?model=asr", content=b"abcd").status_code == 413
    for url in ("file:///etc/hosts", "https://user@example.com", "http://host:5000"):
        with pytest.raises(ValueError):
            media_fetch.validate(url)
    for address in ("127.0.0.1", "::1", "10.0.0.1", "169.254.169.254", "::ffff:127.0.0.1"):
        with pytest.raises(ValueError):
            media_fetch.public_addresses(address, 443)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_long_audio_offsets(client):
    audio = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "301", "-f", "flac", "pipe:1"]
    )
    result = client.post("/ui/subtitles/transcribe?model=asr", content=audio)
    assert result.status_code == 200, result.text
    assert [s["start"] for s in result.json()["segments"]] == [0, 300]
