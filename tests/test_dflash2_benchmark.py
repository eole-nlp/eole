"""Check the DFlash2 report contract without running on a GPU."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


spec = importlib.util.spec_from_file_location(
    "dflash2_benchmark", Path(__file__).resolve().parents[1] / "recipes/qwen38/dflash2.py"
)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


def test_timing_excludes_warmup_and_keeps_output_checks_separate():
    predictor = SimpleNamespace(
        max_length=12,
        decode_timings=[],
        dflash2=object(),
        _speculative_drafted_tokens=10,
        _speculative_accepted_tokens=7,
    )
    limits = []

    def infer_list(prompts):
        assert prompts == ["prompt"]
        limits.append(predictor.max_length)
        predictor.decode_timings.append((predictor.max_length - 1, 0.5))
        return [], [], [["continuation"]]

    sync = Mock()
    record = recipe.measure(
        SimpleNamespace(predictor=predictor, infer_list=infer_list), "prompt", "dflash2", 3, 4, sync
    )
    assert limits == [4, 12, 12, 12]
    assert sync.call_count == 6
    assert record["timing"]["warmup_max_tokens"] == 4
    assert record["timing"]["median_decode_tokens_per_second"] == 22
    assert len(record["timing"]["repetitions"]) == 3
    assert record["output_checks"]["identical_text_across_repetitions"]


def test_timing_rejects_dflash2_fallback():
    predictor = SimpleNamespace(max_length=8, decode_timings=[], dflash2=None, _speculative_drafted_tokens=0)

    def infer_list(prompts):
        predictor.decode_timings.append((7, 0.5))
        return [], [], [["text"]]

    with pytest.raises(RuntimeError, match="Expected dflash2 decoding, observed off"):
        recipe.measure(SimpleNamespace(predictor=predictor, infer_list=infer_list), "prompt", "dflash2", 1, 4, Mock())


def test_block_size_override_leaves_pinned_drafter_intact(tmp_path):
    source, scratch = tmp_path / "source", tmp_path / "scratch"
    source.mkdir()
    scratch.mkdir()
    config = source / "config.json"
    config.write_text('{"dflash_config":{"block_size":8}}', encoding="utf-8")
    (source / "model.safetensors").write_bytes(b"fixture")
    before = recipe.file_sha256(config)

    assert recipe.prepare_drafter(source, 10, scratch) == scratch
    assert recipe.file_sha256(config) == before
    assert json.loads((scratch / "config.json").read_text())["dflash_config"]["block_size"] == 10
    assert (scratch / "model.safetensors").resolve() == (source / "model.safetensors").resolve()


def test_sweep_interleaves_fresh_processes_and_summarizes_process_medians(monkeypatch, tmp_path):
    from recipes.qwen38 import dflash2_sweep

    samples = iter((241.3, 280.0, 284.0, 217.4))
    order = []

    def run(command, *, check):
        assert check
        assert command[1].endswith("dflash2.py")
        order.append(int(command[command.index("--block-size") + 1]))
        Path(command[-1]).write_text(json.dumps({"timing": {"median_decode_tokens_per_second": next(samples)}}))

    monkeypatch.setattr(dflash2_sweep.subprocess, "run", run)
    args = SimpleNamespace(
        output_dir=tmp_path / "sweep",
        model="target",
        target_origin="target revision",
        drafter="drafter",
        drafter_origin="drafter revision",
        fixture="scenario_code_python",
        max_tokens=2048,
        context_length=64000,
        warmup_tokens=128,
        repeats=3,
        drafter_quantization="int8",
        vocabulary_quantization="int8",
        block_sizes=[8, 10],
        processes=2,
    )
    dflash2_sweep.sweep(args)

    assert order == [8, 10, 10, 8]
    summary = json.loads((args.output_dir / "summary.json").read_text())
    block8 = summary["profiles"][0]
    assert block8["min_decode_tok_s"] == 217.4
    assert block8["median_decode_tok_s"] == pytest.approx(229.35)
    assert block8["max_decode_tok_s"] == 241.3
    assert all((args.output_dir / run["report"]).is_file() for run in summary["runs"])
