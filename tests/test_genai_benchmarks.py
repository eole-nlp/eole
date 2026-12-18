from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.genai.report import render, summarize
from benchmarks.genai.run import measure


@pytest.mark.parametrize("setting,expected", [({}, True), ({"tie_word_embeddings": False}, False)])
def test_gemma_text_tied_head(setting, expected):
    from eole.models.hf_config import build_config_dict

    config = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        query_pre_attn_scalar=16,
        sliding_window=512,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        rope_theta=1000000,
        **setting
    )
    model, _, _ = build_config_dict(SimpleNamespace(config=config, arch="Gemma3ForCausalLM"))
    assert model["share_decoder_embeddings"] is expected


@pytest.mark.parametrize("batch", [1, 4])
def test_warmup_and_sync(batch):
    sync = Mock()
    prompts = [[i] for i in range(1, 5)]
    runs = measure(lambda rows: rows, prompts, batch, 2, sync, 3, 0)
    assert len(runs) == 3 and all(run["ids"] == prompts for run in runs)
    assert sync.call_count == 2 * 4 * (4 // batch)


@pytest.mark.parametrize("bad", [[], [0, 0], [3, 4, 5]])
def test_invalid_generation(bad):
    with pytest.raises(ValueError):
        measure(lambda rows: [bad], [[2]], 1, 2, Mock(), 1, 0)


def test_weighted_rate_and_comparison():
    spec = dict(prompts=[[2]] * 4, limit=2, repeats=1, stops=[1, 106])
    run = dict(seconds=[1, 1, 1, 5], ids=[[3, 4]] * 4)
    profile = dict(engine="ct2", batch=1, runs=[run], comparison=spec, weights={})
    assert summarize(profile) == (1, 1000, 5000, 4, True)
    native = dict(profile, engine="eole")
    optimized = dict(native, environment={"eole_options": {"cpu_backend": "onednn"}})
    assert "eole (oneDNN)" in render([profile, native, optimized])
    assert "Exact vs eole |" in render([optimized, native])
    with pytest.raises(ValueError, match="Duplicate"):
        render([profile, profile])
    with pytest.raises(ValueError, match="Mismatched"):
        render([profile, dict(profile, comparison=dict(spec, limit=3))])


def test_workload_limits():
    from benchmarks.genai.run import workload

    essays, limit = workload("essays", None)
    assert len(set(essays)) == 4 and all("500-word" in prompt for prompt in essays)
    assert limit == 1536
    assert workload("short", None)[1] == 64
    assert workload("essays", 512) == (essays, 512)


def test_hf_cache_options(monkeypatch):
    from benchmarks.genai.run import CausalHF, CONTEXT
    from recipes.translategemma.translate import HFTranslator

    generate = Mock()
    monkeypatch.setattr(HFTranslator, "generate", generate)
    engine = object.__new__(CausalHF)
    engine.generate([[2, 4]])
    generate.assert_called_once_with(
        [[2, 4]], cache_implementation="static", max_cache_len=CONTEXT, disable_compile=True
    )


@pytest.mark.parametrize("kind", ["packed", "mkldnn", "sgemm"])
def test_project(kind):
    import torch

    from benchmarks.genai.cpu import projection

    if kind != "sgemm" and not torch.backends.mkldnn.is_available():
        pytest.skip("Requires oneDNN")
    if kind == "packed" and not hasattr(torch.ops.mkldnn, "_reorder_linear_weight"):
        pytest.skip("Requires linear weight packing")
    weight = torch.randn(32, 64)
    forward = projection(weight, kind, lambda x, w: x @ w.T)
    for length in (1, 7):
        x = torch.randn(1, length, 64)
        torch.testing.assert_close(forward(x), torch.nn.functional.linear(x, weight), atol=1e-5, rtol=1e-4)


def test_cpu_scope_and_tied_head():
    import torch

    from benchmarks.genai.cpu import configure

    model = torch.nn.Module()
    model.decoder = torch.nn.Linear(8, 8, bias=False)
    model.generator = torch.nn.Linear(8, 16, bias=False)
    model.embeddings = torch.nn.Embedding(16, 8)
    model.generator.weight = model.embeddings.weight
    gemm = Mock(side_effect=lambda x, w: x @ w.T)
    assert configure(model, gemm, "sgemm", "head", False) == 1
    x = torch.randn(1, 8)
    model.decoder(x)
    gemm.assert_not_called()
    torch.testing.assert_close(model.generator(x), x @ model.embeddings.weight.T)
    gemm.assert_called_once()
    assert model.generator.weight is model.embeddings.weight
