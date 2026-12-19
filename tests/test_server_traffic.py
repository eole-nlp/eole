"""Serving limits must cover streaming, queue wait and disconnect cleanup."""

import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

from fastapi import HTTPException
from fastapi.testclient import TestClient
import yaml

from eole.server.app import create_app
from eole.server.model import Model, QueuedRequest, Server
from eole.server.traffic import ROUTES, Traffic, TrafficMiddleware


def test_drain_and_metrics(tmp_path):
    marker = tmp_path / "drain"
    config = tmp_path / "server.yaml"
    data = {"models_root": ".", "models": [{"id": "test", "path": "."}]}
    config.write_text(yaml.safe_dump(data))
    with TestClient(create_app(config)) as client:
        assert client.get("/metrics").status_code == 404
    data["serving"] = {"metrics": True, "drain_file": str(marker), "max_request_bytes": 4}
    config.write_text(yaml.safe_dump(data))
    with TestClient(create_app(config)) as client:
        marker.touch()
        assert client.get("/ready").status_code == 503
        assert client.get("/health").status_code == 200
        for path in ROUTES:
            response = client.post(path, content=b"large")
            assert response.status_code == 503
            assert response.headers["retry-after"] == "1"
        marker.unlink()
        assert client.get("/ready").status_code == 200
        assert client.post("/infer", content=b"large").status_code == 413
        assert client.post("/infer", json={}).status_code == 422
        metrics = client.get("/metrics").text
        assert "eole_requests_active 0\n" in metrics
        assert "eole_request_duration_seconds_count 2\n" in metrics
        assert 'eole_requests_total{route="native",outcome="too_large"} 1' in metrics


class TrafficTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.scope = {"type": "http", "method": "POST", "path": "/v1/messages"}
        self.frames = asyncio.Queue()
        self.frames.put_nowait({"type": "http.request", "body": b"{}"})
        self.sent = []
        self.entered = asyncio.Event()
        self.cleaned = asyncio.Event()

    async def send(self, message):
        self.sent.append(message)

    async def stream(self, scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        self.entered.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            self.cleaned.set()

    def test_invalid_limits(self):
        for options in ({"max_in_flight": True}, {"queue_timeout": -1}, {"request_timeout": float("inf")}, {"typo": 1}):
            with self.assertRaises(ValueError):
                Traffic(**options)

    async def test_disconnect_releases_shared_slot_after_cleanup(self):
        server = Server()
        server.traffic = Traffic(max_in_flight=1)
        app = TrafficMiddleware(self.stream, server)
        task = asyncio.create_task(app(self.scope, self.frames.get, self.send))
        await asyncio.wait_for(self.entered.wait(), 1)
        for path in ROUTES:
            await app(dict(self.scope, path=path), Mock(), self.send)
            self.assertEqual(self.sent[-2]["status"], 429)
        self.frames.put_nowait({"type": "http.disconnect"})
        await asyncio.wait_for(task, 1)
        self.assertTrue(self.cleaned.is_set())
        self.assertEqual(server.traffic.active, 0)
        self.assertEqual(server.traffic.finished["messages", "cancelled"], 1)

    async def test_timeout_after_headers_ends_stream_with_error(self):
        server = SimpleNamespace(traffic=Traffic(request_timeout=0.05))
        await TrafficMiddleware(self.stream, server)(self.scope, self.frames.get, self.send)
        self.assertTrue(self.cleaned.is_set())
        self.assertEqual(len(self.sent), 2)
        self.assertIn(b"event: error", self.sent[-1]["body"])
        self.assertIn(b"timeout_error", self.sent[-1]["body"])
        self.assertEqual(server.traffic.finished["messages", "timeout"], 1)

    async def test_chunked_upload_size_and_deadline(self):
        for chunk, status in ((b"abc", 413), (None, 504)):
            server = SimpleNamespace(traffic=Traffic(max_request_bytes=3, request_timeout=0.05))
            frames = asyncio.Queue()
            frames.put_nowait({"type": "http.request", "body": b"a", "more_body": True})
            if chunk:
                frames.put_nowait({"type": "http.request", "body": chunk})
            await TrafficMiddleware(Mock(), server)(self.scope, frames.get, self.send)
            self.assertEqual(self.sent[-2]["status"], status)
            self.assertEqual(server.traffic.active, 0)

    async def test_queue_deadline_reclaims_slot(self):
        model = Model(traffic=Traffic(queue_timeout=0.05), max_pending=1)
        model.loaded = True
        model.ensure_batch_processor = AsyncMock()
        with self.assertRaises(HTTPException) as error:
            await asyncio.wait_for(model.infer_async("expired"), 1)
        self.assertEqual(error.exception.status_code, 504)
        retry = asyncio.create_task(model.infer_async("retry"))
        await asyncio.sleep(0)
        request = model.request_queue.get_nowait()
        self.assertEqual(request.inputs, "retry")
        request.future.set_result("ok")
        self.assertEqual(await retry, "ok")

    async def test_unload_rejects_collected_and_pending_requests(self):
        server = Server()
        model = server.models["test"] = Model(pre_config={"batch_size": 1})
        model.loaded = True
        model.unload = Mock()
        model._process_batch = AsyncMock(side_effect=self.hold)
        first = asyncio.create_task(model.infer_async("first"))
        await asyncio.wait_for(self.entered.wait(), 1)
        second = asyncio.create_task(model.infer_async("second"))
        await asyncio.sleep(0)
        await server.unload_model("test")
        for task in (first, second):
            with self.assertRaises(HTTPException) as error:
                await asyncio.wait_for(task, 1)
            self.assertEqual(error.exception.status_code, 503)

    async def test_group_failure_does_not_poison_next_forward(self):
        model = Model()
        calls = []

        def infer(inputs, settings):
            calls.append(inputs)
            if settings["bad"]:
                raise ValueError("invalid settings")
            return [0], None, ["valid"]

        model.engine = SimpleNamespace(_thread_pool=None, infer_list=infer)
        loop = asyncio.get_running_loop()
        bad = QueuedRequest("bad", {"bad": True}, False, loop.create_future(), 0)
        good = QueuedRequest("good", {"bad": False}, False, loop.create_future(), 0)
        await model._process_batch([bad, good])
        with self.assertRaisesRegex(ValueError, "invalid settings"):
            await bad.future
        self.assertEqual(await good.future, ([0], ["valid"]))
        self.assertEqual(calls, [["bad"], ["good"]])

    async def test_concurrent_cold_load_is_shared(self):
        model = Model()

        def load():
            model.loaded = True

        model.load = Mock(side_effect=load)
        await asyncio.gather(model.ensure_loaded(), model.ensure_loaded())
        model.load.assert_called_once()

    async def hold(self, batch):
        self.entered.set()
        await asyncio.Future()
