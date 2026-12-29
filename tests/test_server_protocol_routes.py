"""Protocol registration preserves public aliases and response contracts."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from eole.server.traffic import Traffic
from eole.server.app import AppRoutes, create_app, register_app_routes
from eole.server.ui import UIRoutes, register_ui
from eole.server.ui_documents import import_document
from eole.server.ui_knowledge import KnowledgeRoutes
from eole.server.ui_ocr import OCRRoutes
from eole.server.ui_translation import TranslationRoutes
from eole.server.openai_chat import OpenAIChatRoutes, register_openai_chat


def make_client(*, full=False):
    class FakeModel:
        loaded = True
        engine = SimpleNamespace(infer_list_stream=lambda prompt, settings, cancel_event=None: iter(["Hello"]))

        def get_model_limits(self):
            return 128, 1024

        def count_tokens(self, prompt, *, is_chat_prompt=False):
            return 17

        def apply_chat_template(self, messages, **kwargs):
            return "rendered prompt"

        async def infer_async(self, inputs, settings, is_chat):
            if full:
                raise HTTPException(429, "queue full")
            return [[0.0]], [["Hello"]]

    async def load(model_id):
        pass

    server = SimpleNamespace(
        traffic=Traffic(),
        models={"qwen": FakeModel()},
        start=lambda config: None,
        maybe_load_model=load,
        unload_model=load,
    )
    with patch("eole.server.app.Server", return_value=server):
        app = create_app("unused.yaml")
    return TestClient(app)


class TestProtocolRoutes(unittest.TestCase):
    def setUp(self):
        self.client = make_client()
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_overload_status_and_protocol_errors(self):
        with make_client(full=True) as client:
            response = client.post("/infer", json={"model": "qwen", "inputs": "Hi"})
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.json()["detail"], "queue full")
            for path in ["/v1/messages", "/v1/chat/completions"]:
                response = client.post(
                    path, json={"model": "qwen", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32}
                )
                self.assertEqual(response.status_code, 429)
                self.assertEqual(response.json()["error"]["type"], "rate_limit_error")

    def test_anthropic_message_routes(self):
        for path in ["/v1/messages", "/anthropic/v1/messages"]:
            for stream in [False, True]:
                with self.subTest(path=path, stream=stream):
                    response = self.client.post(
                        path,
                        json={
                            "model": "qwen",
                            "messages": [{"role": "user", "content": "Hi"}],
                            "max_tokens": 32,
                            "stream": stream,
                        },
                    )
                    self.assertTrue(response.status_code == 200)
                    if stream:
                        self.assertTrue("event: message_start" in response.text)
                        self.assertTrue('"text": "Hello"' in response.text)
                        self.assertTrue("event: message_stop" in response.text)
                    else:
                        self.assertTrue(response.json()["content"] == [{"type": "text", "text": "Hello"}])
                        self.assertTrue(response.json()["stop_reason"] == "end_turn")

    def test_anthropic_token_count_routes(self):
        for path in ["/v1/messages/count_tokens", "/anthropic/v1/messages/count_tokens"]:
            with self.subTest(path=path):
                response = self.client.post(
                    path, json={"model": "qwen", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32}
                )
                self.assertTrue(response.status_code == 200)
                self.assertTrue(response.json() == {"input_tokens": 17})

    def test_model_discovery_routes(self):
        for path in ["/v1/models", "/anthropic/v1/models", "/v1/models/qwen", "/anthropic/v1/models/qwen"]:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertTrue(response.status_code == 200)
                body = response.json()
                model = body["data"][0] if "data" in body else body
                self.assertTrue(model["id"] == "qwen")
                self.assertTrue((model["max_tokens"], model["max_input_tokens"]) == (128, 1024))

    def test_openai_chat_routes(self):
        for path in ["/v1/chat/completions", "/openai/chat/completions"]:
            for stream in [False, True]:
                with self.subTest(path=path, stream=stream):
                    response = self.client.post(
                        path, json={"model": "qwen", "messages": [{"role": "user", "content": "Hi"}], "stream": stream}
                    )
                    self.assertTrue(response.status_code == 200)
                    if stream:
                        self.assertTrue('"content":"Hello"' in response.text)
                        self.assertTrue("data: [DONE]" in response.text)
                    else:
                        self.assertTrue(response.json()["choices"][0]["message"]["content"] == "Hello")
                        self.assertTrue(response.json()["choices"][0]["finish_reason"] == "stop")

    def test_openai_chat_handlers_are_importable(self):
        """The routes point at a method, not at a closure inside register_*()."""

        app = FastAPI()
        register_openai_chat(app, SimpleNamespace(models={}))
        endpoints = {route.path: route.endpoint for route in app.routes if route.path.endswith("/chat/completions")}
        self.assertEqual(set(endpoints), {"/v1/chat/completions", "/openai/chat/completions"})
        for endpoint in endpoints.values():
            self.assertNotIn("<locals>", endpoint.__qualname__)
            self.assertIsInstance(endpoint.__self__, OpenAIChatRoutes)

    def test_unknown_model_id_returns_404(self):
        """The native routes answer an unknown model id like the API routes."""
        response = self.client.post("/infer", json={"model": "nope", "inputs": "Hi"})
        self.assertEqual(response.status_code, 404)
        response = self.client.post("/unload_model", params={"model_id": "nope"})
        self.assertEqual(response.status_code, 404)

    def test_app_routes_point_at_importable_methods(self):
        app = FastAPI()
        register_app_routes(app, SimpleNamespace(models={}))
        endpoints = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
        expected = {"/models", "/unload_model", "/health", "/infer"}
        self.assertTrue(expected <= set(endpoints))
        for path in expected:
            endpoint = endpoints[path]
            self.assertNotIn("<locals>", endpoint.__qualname__)
            self.assertIsInstance(endpoint.__self__, AppRoutes)

    def test_ui_routes_point_at_importable_handlers(self):
        server = SimpleNamespace(
            models={},
            knowledge_config={},
            model_policy=None,
            model_lock=asyncio.Lock(),
            workspace={},
            model_activity=None,
        )
        app = FastAPI()
        register_ui(app, server)
        endpoints = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
        handlers = {
            "/": UIRoutes,
            "/ui/state": UIRoutes,
            "/ui/cancel/{request_id}": UIRoutes,
            "/ui/chat": UIRoutes,
            "/ui/transcribe": UIRoutes,
            "/ui/knowledge/info": KnowledgeRoutes,
            "/ui/knowledge/embedding-device": KnowledgeRoutes,
            "/ui/knowledge/session": KnowledgeRoutes,
            "/ui/knowledge/collections": KnowledgeRoutes,
            "/ui/knowledge/collections/{collection_id}": KnowledgeRoutes,
            "/ui/knowledge/collections/{collection_id}/documents/{document_id}": KnowledgeRoutes,
            "/ui/knowledge/collections/{collection_id}/import": KnowledgeRoutes,
            "/ui/knowledge/collections/{collection_id}/ask": KnowledgeRoutes,
            "/ui/ocr/import": OCRRoutes,
            "/ui/ocr/page": OCRRoutes,
            "/ui/translate": TranslationRoutes,
        }
        self.assertTrue(set(handlers) <= set(endpoints))
        for path, expected in handlers.items():
            endpoint = endpoints[path]
            self.assertNotIn("<locals>", endpoint.__qualname__)
            self.assertIsInstance(endpoint.__self__, expected)
        self.assertIs(endpoints["/ui/translation/import"], import_document)
