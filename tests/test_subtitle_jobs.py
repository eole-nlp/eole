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
        infer_async=AsyncMock(
            side_effect=[(None, [["B"], ["A｟newline｠AA"]]), ValueError("retry"), (None, [["D"], ["CCC"]])]
        ),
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
        track = url + "/track?language=French"
        assert client.get(track).json()["translations"] == ["A\nAA", "B"]
        assert client.put(track, json=[""]).status_code == 422
        assert client.put(track, json=["AAA\n& edited", "B"]).status_code == 204
        with ZipFile(BytesIO(client.get(url + "/download").content)) as z:
            assert b"AAA\n&amp; edited" in z.read("translations/fr.srt").split(b"\n\n")[0]
            assert z.read("translations/de.vtt").startswith(b"WEBVTT")
        assert client.delete(url).status_code == 204
        assert client.get(url).status_code == 404

        model.infer_async.side_effect = [ValueError("invalid output"), (None, [["B"]]), (None, [["AAA"]])]
        url = base + "/" + client.post(base, json={**spec, "targets": ["French"], "use_context": True}).json()["id"]
        assert wait(client, url)["done"] == ["French"]
        contextual, first, second = model.infer_async.call_args_list[-3:]
        assert "Previous cue: aaa" in contextual.args[0][0]
        assert "Next cue: b" in contextual.args[0][1]
        assert all("cue:" not in call.args[0][0] for call in (first, second))


def test_pause_and_resume_partial_language(tmp_path, monkeypatch):
    import asyncio
    import threading

    monkeypatch.setenv("EOLE_SUBTITLE_DIR", str(tmp_path))
    started = threading.Event()
    release = threading.Event()
    calls = []

    async def predict(inputs, settings):
        calls.append(inputs)
        started.set()
        await asyncio.to_thread(release.wait, 5)
        return None, [["Bonjour"]]

    model = SimpleNamespace(
        loaded=True,
        translation_config={"prompt_style": "instruction"},
        engine=SimpleNamespace(config=SimpleNamespace(data_type="text"), predictor=None, output_limit_reached=False),
        apply_chat_template=lambda messages: messages[0]["content"],
        get_model_limits=lambda: (512, 0),
        infer_async=predict,
    )
    workspace = Workspace()
    workspace.prepare = AsyncMock()
    app = FastAPI()
    register_jobs(app, SimpleNamespace(models={"mt": model}), workspace)
    with TestClient(app) as client:
        spec = dict(
            model="mt",
            source="English",
            targets=["French"],
            batch_size=1,
            segments=[dict(start=0, end=1, text="Hi"), dict(start=2, end=3, text="Hello")],
        )
        base = "/ui/subtitles/jobs"
        url = base + "/" + client.post(base, json=spec).json()["id"]
        assert started.wait(3)
        assert client.post(url + "/pause").status_code == 200
        release.set()
        state = wait(client, url)
        assert state["status"] == "paused" and state["count"] == 1
        assert client.post(url + "/resume").status_code == 200
        assert wait(client, url)["done"] == ["French"]
        assert len(calls) == 2


def test_sentence_continuations():
    from eole.server.subtitle_jobs import TranslationJob, finish_track

    source = ["un mois de", "janvier. Peggy avec", "nos équipes.", "nos amis", "et", "à Paris"]
    job = TranslationJob(
        model="mt", targets=["English"], segments=[dict(start=i, end=i + 1, text=t) for i, t in enumerate(source)]
    )
    texts = ["a month of", "January. Peggy with", "Our teams.", "Our friends", "And", "Paris"]
    finish_track(job, "English", texts)
    assert texts == ["a month of", "January. Peggy with", "our teams.", "Our friends", "and", "Paris"]
