"""Chat routes must share the streaming worker even for JSON completions."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from eole.predict.continuous_service import ContinuousService
from eole.server.lifecycle import ModelLifecycleMiddleware
from eole.server.openai_chat import register_openai_chat
from tests.test_responses_api import FakeModel


@pytest.fixture
def chat():
    model = FakeModel()
    model.continuous = SimpleNamespace(validate=ContinuousService.validate)
    server = SimpleNamespace(models={"test": model}, maybe_load_model=AsyncMock())
    app = FastAPI()
    app.add_middleware(ModelLifecycleMiddleware, server=server)
    register_openai_chat(app, server)
    with TestClient(app) as client:
        yield client, model


def payload(text="hello", **kwargs):
    return dict(model="test", messages=[dict(role="user", content=text)], **kwargs)


def test_overlapping_json_and_stream(chat):
    client, model = chat
    barrier = Barrier(2)

    def generate(prompt, settings, generation_stats, cancel_event):
        assert "top_p" not in settings
        barrier.wait(timeout=5)
        yield prompt
        generation_stats.update(output_tokens=2, stopped_on_eos=False)

    model.infer_list_stream = generate
    with ThreadPoolExecutor(2) as pool:
        future = pool.submit(client.post, "/v1/chat/completions", json=payload("short", max_tokens=2))
        response = client.post("/openai/chat/completions", json=payload("longer prompt", stream=True, temperature=0))
        result = future.result().json()
    assert result["choices"][0]["message"]["content"] == "short"
    assert result["choices"][0]["finish_reason"] == "length"
    assert result["usage"]["completion_tokens"] == 2
    lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    assert lines.pop() == "[DONE]"
    choices = [json.loads(line)["choices"][0] for line in lines]
    assert choices[0]["delta"]["role"] == "assistant"
    assert "".join(c["delta"].get("content") or "" for c in choices) == "longer prompt"
    assert choices[-1]["finish_reason"] == "length"


@pytest.mark.parametrize("stream", [True, False])
def test_queue_full_then_reuse(chat, stream):
    client, model = chat
    original = model.infer_list_stream

    def full(*args, **kwargs):
        raise RuntimeError("Continuous serving request queue is full")

    model.infer_list_stream = full
    response = client.post("/v1/chat/completions", json=payload(stream=stream))
    assert response.status_code == 429
    model.infer_list_stream = original
    model.stats = dict(output_tokens=2, stopped_on_eos=True)
    assert client.post("/v1/chat/completions", json=payload(stream=stream)).status_code == 200


@pytest.mark.parametrize(
    "options",
    [
        dict(top_p=0.95),
        dict(temperature=0.7),
        dict(top_k=5),
        dict(stop="x"),
        dict(max_completion_tokens=129),
        dict(presence_penalty=1),
        dict(tools=[{}]),
    ],
)
def test_unsupported_options_never_reach_worker(chat, options):
    client, model = chat
    model.infer_list_stream = None
    response = client.post("/v1/chat/completions", json=payload(stream=True, **options))
    assert response.status_code == 400


def test_close_after_first_event_cancels_worker():
    import asyncio
    from threading import Event
    from eole.server.openai_chat import OpenAIChatRoutes

    model = FakeModel()
    model.continuous = SimpleNamespace(validate=ContinuousService.validate)
    cancelled = Event()

    def generate(prompt, settings, generation_stats, cancel_event):
        yield "Hello"
        if cancel_event.wait(3):
            cancelled.set()

    model.infer_list_stream = generate

    async def disconnect():
        events = OpenAIChatRoutes(None)._stream_events(model, "test", "prompt", {}, None)
        assert "assistant" in await anext(events)
        await events.aclose()

    asyncio.run(disconnect())
    assert cancelled.is_set()
