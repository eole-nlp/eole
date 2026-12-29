"""Workspace dictation without a GPU or a microphone."""

import asyncio
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
import wave

from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
import pytest
import torch
import yaml

from eole.inputters.audio_corpus import AudioCorpus, AudioCorpusIterator
from eole.server.app import create_app
from eole.server.audio import InvalidAudio, decode_recording, transcribe
from eole.server.model import Model, Server
from eole.server.ui import UIRoutes
from eole.server.ui_runtime import Workspace


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "serve.yaml"
    path.write_text(
        yaml.safe_dump(
            dict(
                models_root=".",
                model_policy="single",
                workspace=dict(models=dict(audio="speech")),
                models=[dict(id="chat", path="."), dict(id="speech", path=".", config=dict(data_type="audio"))],
            )
        )
    )
    return path


def test_dictation_is_opt_in(config):
    data = yaml.safe_load(config.read_text())
    data["workspace"]["models"]["audio"] = "chat"
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="data_type: audio"):
        create_app(config)
    del data["workspace"]
    config.write_text(yaml.safe_dump(data))
    with TestClient(create_app(config)) as client:
        assert client.post("/ui/transcribe", content=b"audio").status_code == 404


def load_speech(model):
    assert model.model_id == "speech"
    model.loaded = True
    model.engine = SimpleNamespace(
        config=SimpleNamespace(data_type="audio", world_size=1),
        predictor=SimpleNamespace(sample_rate=16000),
        terminate=lambda: None,
    )


def test_transcribe(config):
    def check_models(client, loaded):
        state = client.get("/ui/state").json()
        chat, audio = state["models"]
        assert chat["chat_available"] and not chat["audio"]
        assert audio["loaded"] is loaded and audio["audio"]
        assert not audio["chat_available"] and not audio["translation"]["available"]
        assert not audio["streaming_supported"]
        return state

    waveform = torch.zeros(16000)
    with (
        patch.object(Model, "load", load_speech),
        patch.object(Model, "infer_async", AsyncMock(return_value=([[0]], [[" hello "]]))) as infer,
        patch("eole.server.ui.Hardware.read", return_value={}),
        patch("eole.server.audio.load_audio", return_value=waveform) as decode,
        TestClient(create_app(config)) as client,
    ):
        headers = {"content-type": "audio/webm"}
        check_models(client, loaded=False)
        response = client.post("/ui/transcribe", content=b"clip\n", headers=headers)
        assert response.json() == {"text": "hello"}
        state = check_models(client, loaded=True)
        assert not state["active"] and state["recent"][0]["status"] == "complete"
        assert "hello" not in str(state["recent"])
        decode.assert_called_once_with(b"clip\n", sample_rate=16000, max_seconds=120)
        infer.assert_awaited_once_with([waveform], settings=dict(task="transcribe", timestamps="none", n_best=1))


@pytest.mark.parametrize(
    "decoded, status",
    [(RuntimeError("codec error"), 422), (torch.zeros(1599), 422), (ImportError("missing codec"), 503)],
)
def test_rejected_recording_keeps_chat_loaded(config, decoded, status):
    server = Server()
    with (
        patch("eole.server.app.Server", return_value=server),
        patch.object(Model, "load") as load,
        patch.object(Model, "infer_async") as infer,
        patch("eole.server.ui.Hardware.read", return_value={}),
        patch("eole.server.audio.load_audio", side_effect=[decoded]),
        TestClient(create_app(config)) as client,
    ):
        chat = server.models["chat"]
        chat.loaded = True
        chat.engine = SimpleNamespace(predictor=None, terminate=lambda: None)
        response = client.post("/ui/transcribe", content=b"invalid", headers={"content-type": "audio/webm"})
        assert response.status_code == status
        assert chat.loaded and not server.models["speech"].loaded
        assert client.get("/ui/state").json()["recent"][0]["status"] == "error"
        load.assert_not_called()
        infer.assert_not_awaited()


def test_reject_invalid_inputs_before_loading(config):
    with patch.object(Model, "load") as load, TestClient(create_app(config)) as client:
        headers = {"content-type": "audio/mp4; codecs=mp4a.40.2"}
        assert client.post("/ui/transcribe", json={"file": "path"}).status_code == 415
        assert client.post("/ui/transcribe", headers=headers, content=b"").status_code == 422
        with patch("eole.server.audio.MAX_BYTES", 4):
            assert client.post("/ui/transcribe", headers=headers, content=iter([b"abc", b"de"])).status_code == 413
        assert client.post("/infer", json=dict(model="speech", inputs="file.wav")).status_code == 422
        message = dict(role="user", content="test")
        assert client.post("/ui/chat", json=dict(model="speech", messages=[message])).status_code == 422
        assert client.post("/ui/translate", json=dict(model="speech", text="file.wav")).status_code == 422
        load.assert_not_called()


def test_decode_recording_requires_bounded_bytes():
    with patch("eole.server.audio.MAX_BYTES", 4), patch("eole.server.audio.load_audio") as decode:
        for invalid in ("path", b"", b"large"):
            with pytest.raises(InvalidAudio):
                decode_recording(invalid, 16000)
        decode.assert_not_called()
        decode.return_value = torch.zeros(1599)
        with pytest.raises(InvalidAudio, match="too short"):
            decode_recording(b"clip", 16000)


def test_bounded_audio_and_memory_labels():
    try:
        from torchcodec.decoders import AudioDecoder  # noqa: F401
    except (ImportError, RuntimeError) as exc:
        pytest.skip(str(exc))
    stream = BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\x01\x0a" * 16000)
    data = stream.getvalue()
    waveform = decode_recording(data, 16000)
    assert waveform.shape == (16000,)
    corpus = AudioCorpus("test", [data, waveform])
    examples = list(AudioCorpusIterator(corpus, None))
    assert len(examples) == 2
    for example, _, _ in examples:
        assert example["audio_file"] == "<memory>"
        torch.testing.assert_close(example["src"], waveform)
    with pytest.raises(ValueError, match="mono"):
        list(AudioCorpusIterator(AudioCorpus("test", [waveform.unsqueeze(0)]), None))
    with patch("eole.server.audio.MAX_SECONDS", 0.5):
        for bad in (data, b"not audio"):
            with pytest.raises(InvalidAudio):
                decode_recording(bad, 16000)


class TestDictationLifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.server = Server()
        self.server.model_policy = "single"
        self.model = Model(model_id="speech", pre_config={"data_type": "audio"})
        self.server.models["speech"] = self.model

    async def test_transcribe_under_api_lease_without_workspace(self):
        self.model.infer_async = AsyncMock(return_value=([[0]], [[" hello "]]))
        with (
            patch.object(Model, "load", load_speech),
            patch("eole.server.audio.load_audio", return_value=torch.zeros(8000)),
        ):
            async with self.server.model_lock:
                await self.server.maybe_load_model("speech", audio=True)
                text = await asyncio.wait_for(transcribe(self.model, b"clip"), 2)
        self.assertEqual(text, "hello")

    async def test_cold_predictor_with_a_custom_sample_rate(self):
        async def prepare():
            load_speech(self.model)
            self.model.engine.predictor.sample_rate = 8000

        self.model.infer_async = AsyncMock(return_value=([[0]], [["hello"]]))
        with patch("eole.server.audio.decode_recording", side_effect=lambda data, rate: torch.zeros(rate)):
            await transcribe(self.model, b"clip", prepare=prepare)
        (waveforms,) = self.model.infer_async.await_args.args
        self.assertEqual(waveforms[0].numel(), 8000)

    async def test_api_rejects_text_model_before_switching(self):
        self.server.models["chat"] = Model(model_id="chat")
        load_speech(self.model)
        with self.assertRaises(HTTPException) as error:
            await self.server.maybe_load_model("chat", audio=True)
        self.assertEqual(error.exception.status_code, 422)
        self.assertTrue(self.model.loaded)

    def start_dictation(self):
        self.server.workspace = {"models": {"audio": "speech"}}
        self.routes = UIRoutes(self.server, Workspace(self.server), assets=None)
        request = Request(
            {"type": "http", "headers": [(b"content-type", b"audio/webm")]},
            receive=AsyncMock(return_value={"type": "http.request", "body": b"clip"}),
        )
        return asyncio.create_task(self.routes.transcribe(request))

    async def test_cancel_queued_job_skips_model_switch(self):
        self.server.prepare_model = AsyncMock()
        async with self.server.model_lock:
            job = self.start_dictation()
            await asyncio.sleep(0)
            await self.routes.cancel(next(iter(self.routes.active)))
        with self.assertRaises(HTTPException) as error:
            await job
        self.assertEqual(error.exception.status_code, 499)
        self.server.prepare_model.assert_not_awaited()
        self.assertEqual(self.routes.recent[0]["status"], "cancelled")

    async def test_cancel_during_decode_skips_model_switch(self):
        self.server.prepare_model = AsyncMock()

        def decode(data, sample_rate):
            next(iter(self.routes.active.values()))["cancel"].set()
            return torch.zeros(sample_rate)

        with patch("eole.server.audio.decode_recording", decode), self.assertRaises(HTTPException) as error:
            await self.start_dictation()
        self.assertEqual(error.exception.status_code, 499)
        self.server.prepare_model.assert_not_awaited()

    async def test_disconnect_drains_inference_before_model_switch(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def infer(inputs, settings):
            started.set()
            await release.wait()
            return [[0]], [["done"]]

        load_speech(self.model)
        self.model.infer_async = infer
        with patch("eole.server.audio.decode_recording", return_value=torch.zeros(16000)):
            job = self.start_dictation()
            await asyncio.wait_for(started.wait(), 2)
            job.cancel()
            await asyncio.sleep(0)
            self.assertTrue(self.server.model_lock.locked())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await job
        self.assertFalse(self.server.model_lock.locked())
        self.assertEqual(self.routes.recent[0]["status"], "cancelled")


@pytest.mark.skipif(not shutil.which("node"), reason="Node is optional")
def test_browser_dictation():
    subprocess.run(["node", "tests/web/test_dictation.cjs"], cwd=Path(__file__).parents[1], check=True, timeout=20)
