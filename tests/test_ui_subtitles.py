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

    async def predict(inputs, settings):
        duration = len(inputs[0]) / 16000
        cues = [
            dict(start=duration - 0.5, end=duration + 0.1, text="Hello"),
            dict(start=duration, end=duration + 0.5, text="world"),
        ]
        data = {"segments": cues, "words": cues} if settings["timestamps"] == "both" else cues
        return None, [[json.dumps(data)]]

    model.infer_async.side_effect = predict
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
    result = client.post("/ui/subtitles/transcribe?model=asr&words=true", content=audio)
    assert result.status_code == 200, result.text
    # Clip a word that crosses the boundary, but never merge padded words into its text.
    assert result.json()["words"] == [
        dict(start=299.5, end=300, text="Hello"),
        dict(start=300.5, end=301, text="Hello"),
    ]
    assert result.json()["segments"] == [
        dict(start=299.5, end=300, text="Hello world"),
        dict(start=300.5, end=301, text="Hello world"),
    ]


def test_workspace_speech_defaults():
    from eole.server.model import Server

    for recipe in ("serve-showcase", "serve-subtitles", "serve-dictation"):
        server = Server()
        server.start(f"recipes/ui/{recipe}.yaml", load_preloaded=False)
        model = server.models[server.workspace["models"]["audio"]]
        assert ui_subtitles.speech_defaults(model) == {"nano": True, "words": True}
        assert not model.loaded
    whisper = SimpleNamespace(model_id="whisper", model_path="models/whisper")
    assert ui_subtitles.speech_defaults(whisper) == {"nano": False, "words": False}


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_native_sample_rate_and_word_timing_override():
    audio = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "1", "-f", "flac", "pipe:1"]
    )
    cue = dict(start=0, end=1, text="Hello")

    async def predict(inputs, settings):
        assert len(inputs[0]) == 22050
        data = {"segments": [cue], "words": [cue]} if settings["timestamps"] == "both" else [cue]
        return None, [[json.dumps(data)]]

    model = SimpleNamespace(
        loaded=True,
        model_id="speech",
        infer_async=predict,
        engine=SimpleNamespace(
            config=SimpleNamespace(data_type="audio", model=SimpleNamespace(architecture="cohere_asr_v2")),
            predictor=SimpleNamespace(sample_rate=22050),
        ),
    )
    app = FastAPI()
    ui_subtitles.register_subtitles(app, SimpleNamespace(models={"speech": model}), Workspace())
    with TestClient(app) as session:
        path = "/ui/subtitles/transcribe?model=speech"
        assert session.post(path, content=audio).json()["words"] == [cue]
        assert session.post(path + "&words=false", content=audio).json()["words"] == []


def test_media_import_isolates_deployment_secrets(client, monkeypatch):
    monkeypatch.setenv("EOLE_MEDIA_URLS", "1")
    monkeypatch.setenv("EOLE_PASSWORD", "private")
    monkeypatch.setenv("HF_TOKEN", "private")
    child = AsyncMock()
    monkeypatch.setattr(ui_subtitles, "run_child", child)
    response = client.post("/ui/subtitles/import", headers={"x-media-url": "https://example.org/clip"})
    assert response.status_code == 200
    env = child.call_args.kwargs["env"]
    assert "EOLE_PASSWORD" not in env and "HF_TOKEN" not in env
    assert "PATH" in env


@pytest.mark.parametrize("available_at, expected", [(106, [6]), (99, []), (None, [])])
def test_youtube_waits_for_media_availability(monkeypatch, available_at, expected):
    import sys
    from io import BytesIO
    from unittest.mock import MagicMock

    client = MagicMock()
    client.extract_info.return_value = {"url": "https://example.org/video", "available_at": available_at}
    module = MagicMock()
    module.YoutubeDL.return_value.__enter__.return_value = client
    monkeypatch.setitem(sys.modules, "yt_dlp", module)
    waits = []
    monkeypatch.setattr(media_fetch, "time", SimpleNamespace(time=lambda: 100.5, sleep=waits.append))
    opener = MagicMock()

    def open_media(request, timeout):
        assert waits == expected
        response = BytesIO(b"media")
        response.headers = SimpleNamespace(get_content_type=lambda: "video/mp4")
        return response

    opener.open.side_effect = open_media
    monkeypatch.setattr(media_fetch, "build_opener", lambda *args: opener)
    output = BytesIO()
    media_fetch.fetch("https://www.youtube.com/live/example", output)
    assert output.getvalue() == b"media"
