from io import BytesIO
from types import SimpleNamespace
import time
from unittest.mock import AsyncMock
from zipfile import ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from eole.server.subtitle_jobs import register_jobs
from eole.server.ui_runtime import Workspace
from eole.server.ui_translation import model_languages


def test_profiles():
    model = SimpleNamespace(model_id="hy-mt3-7B")
    assert len(model_languages(model)) == 102
    model.model_id = "hy-mt2"
    assert len(model_languages(model)) == 38
    model.translation_config = dict(languages=["Arabic"])
    assert model_languages(model) == ["Arabic"]


def wait(client, url):
    for _ in range(250):
        state = client.get(url).json()
        if state["status"] not in ("queued", "running"):
            return state
        time.sleep(0.01)
    pytest.fail("Job did not finish")


def test_retry_and_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("EOLE_SUBTITLE_DIR", str(tmp_path))
    model = SimpleNamespace(
        loaded=True,
        translation_config={"prompt_style": "instruction"},
        engine=SimpleNamespace(config=SimpleNamespace(data_type="text"), predictor=None, output_limit_reached=False),
        apply_chat_template=lambda messages: messages[0]["content"],
        get_model_limits=lambda: (512, 0),
        infer_async=AsyncMock(side_effect=[(None, [["B"], ["AAA"]]), ValueError("retry"), (None, [["D"], ["CCC"]])]),
    )
    workspace = Workspace()
    workspace.prepare = AsyncMock()
    app = FastAPI()
    register_jobs(app, SimpleNamespace(models={"mt": model}), workspace)
    with TestClient(app) as client:
        spec = dict(
            model="mt",
            source="English",
            targets=["English", "French", "German"],
            segments=[dict(start=0, end=1, text="aaa"), dict(start=2, end=3, text="b")],
        )
        base = "/ui/subtitles/jobs"
        assert client.post(base, json={**spec, "targets": ["unknown"]}).status_code == 422
        url = base + "/" + client.post(base, json=spec).json()["id"]
        state = wait(client, url)
        assert state["done"] == ["French"] and "German" in state["errors"]
        assert client.post(url + "/resume").status_code == 200
        assert wait(client, url)["count"] == 4
        assert model.infer_async.call_count == 3
        with ZipFile(BytesIO(client.get(url + "/download").content)) as z:
            assert b"AAA" in z.read("translations/fr.srt").split(b"\n\n")[0]
            assert z.read("translations/de.vtt").startswith(b"WEBVTT")
        assert client.delete(url).status_code == 204
        assert client.get(url).status_code == 404
