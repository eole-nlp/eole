"""Request overrides belong to one inference operation."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from eole.predict.engine import InferenceEnginePY
from eole.predict.inference import Inference
from eole.server.app import AppRoutes, ChatRequest, TextRequest


@pytest.fixture
def engine():
    engine = InferenceEnginePY.__new__(InferenceEnginePY)
    engine.config = SimpleNamespace(world_size=1, attn_debug=False, align_debug=False)
    engine._build_inference_iterator = lambda **kwargs: SimpleNamespace(transforms={})
    predictor = engine.predictor = Inference.__new__(Inference)
    predictor.max_length = 50
    predictor.beam_size = 4
    predictor.return_gold_log_probs = False
    return engine


def test_overrides_end_with_prediction(engine):
    p = engine.predictor

    def predict(*args, **kwargs):
        p.output_limit_reached = True
        return p.max_length, p.beam_size, p.return_gold_log_probs

    p._predict = predict
    assert engine.infer_list(["a"], {"max_length": 7, "beam_size": 1}) == (7, 1, False)
    assert engine.output_limit_reached
    assert engine.infer_list(["b"]) == (50, 4, False)


def test_failed_scoring_restores_flags_and_overrides(engine):
    p = engine.predictor

    def score(iterator):
        assert p.with_scores and p.return_gold_log_probs and p.max_length == 7
        raise RuntimeError("score failed")

    p._score = score
    with pytest.raises(RuntimeError, match="score failed"):
        engine.score_list(["a"], {"max_length": 7})
    assert p.max_length == 50 and not p.return_gold_log_probs
    assert not hasattr(p, "with_scores")


def test_stream_without_cancel_event_restores_defaults(engine):
    engine.vocabs = {"tgt": SimpleNamespace(ids_to_tokens=["hello"])}
    engine.transform_pipe = None
    engine.logger = Mock()

    def predict(*args, streamer):
        assert engine.predictor.max_length == 7
        streamer.put([0])
        streamer.end()

    engine.predictor._predict = predict
    with ThreadPoolExecutor(1) as engine._thread_pool:
        assert list(engine.infer_list_stream("a", {"max_length": 7})) == ["hello"]
    assert engine.predictor.max_length == 50


@pytest.mark.parametrize("chat", [False, True])
def test_native_infer_passes_only_explicit_settings(chat):
    model = SimpleNamespace(infer_async=AsyncMock(return_value=([[0.0]], [["hello"]])))
    routes = AppRoutes(SimpleNamespace(models={"test": model}, maybe_load_model=AsyncMock()))
    inputs = [{"role": "user", "content": "hi"}] if chat else ["hi"]
    for settings in ({}, {"beam_size": 5, "top_k": 0, "ban_unk_token": False}):
        request = (
            ChatRequest(model="test", messages=inputs, **settings)
            if chat
            else TextRequest(model="test", inputs=inputs, **settings)
        )
        asyncio.run(routes.infer(request))
        model.infer_async.assert_awaited_with(inputs, settings=settings, is_chat=chat)


def test_failed_setup_restores_derived_fields(engine):
    p = engine.predictor
    p._prefix = [1]

    def update_settings(language):
        p._prefix = [2]
        p.language = language
        raise ValueError("invalid prefix")

    p.update_settings = update_settings
    with pytest.raises(ValueError, match="invalid prefix"):
        engine.infer_list(["a"], {"language": "fr"})
    assert p._prefix == [1]
    assert not hasattr(p, "language")
