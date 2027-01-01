"""Small deterministic CPU fixtures for the GPU comparison tools."""

from copy import deepcopy
from pathlib import Path
import re

import pytest
import torch

from benchmarks.parity.compare import compare_audio, compare_scoring, compare_trace
from benchmarks.parity.history import render
from benchmarks.parity.suite import REGISTRY, commands
from benchmarks.parity.trace import capture


def trace(ids):
    steps = [dict(token=i, score=-0.3, runner=3, margin=0.1, chunk=j, offset=0) for j, i in enumerate(ids)]
    return dict(
        inputs="abc",
        model={"sha": "a"},
        limit=8,
        torch="a",
        gpu="test",
        mode="greedy",
        results=[dict(text=str(ids), steps=steps, drafted=0, accepted=0)],
    )


def test_trace_stops_at_divergence_and_ignores_later_scores():
    left, right = trace([0, 1, 2]), trace([0, 2, 2])
    right.update(mode="mtp", draft=3)
    right["results"][0].update(drafted=3, accepted=2)
    right["results"][0]["steps"][-1]["score"] = -10
    result = compare_trace(left, right)
    assert result["matched_prefix_tokens"] == 1
    assert result["max_selected_score_delta"] == 0
    assert result["first_differences"][0]["index"] == 1
    assert result["acceptance"] == pytest.approx(2 / 3)
    assert result["text_matches"] == 0


def test_trace_reports_length_only_difference():
    result = compare_trace(trace([1, 2]), trace([1]))
    assert result["first_differences"] == [dict(prompt=0, index=1, lengths=[2, 1])]


@pytest.mark.parametrize("key", ["inputs", "model", "limit", "gpu", "torch"])
def test_trace_rejects_mixed_workloads(key):
    left = trace([1])
    right = {**left, key: "changed"}
    with pytest.raises(ValueError, match=key):
        compare_trace(left, right)


@pytest.mark.parametrize("mode", ["int8", "mtp"])
def test_no_silent_fallback(mode):
    with pytest.raises(ValueError):
        compare_trace(trace([1]), dict(trace([1]), mode=mode, dense_int8=0))


def test_trace_captures_ties_and_only_committed_tokens(monkeypatch):
    from eole.predict.greedy_search import GreedySearchLM

    strategy = object.__new__(GreedySearchLM)

    def advance(self, log_probs, attn):
        self.alive_seq = log_probs.argmax(-1, keepdim=True)

    def bulk(self, ids, log_probs, count, finished):
        return ids[:, :count]

    monkeypatch.setattr(GreedySearchLM, "advance", advance)
    monkeypatch.setattr(GreedySearchLM, "advance_speculative", bulk)

    class Engine:
        predictor = None

        def infer_list(self, sources):
            strategy.advance(torch.tensor([[0.0, 0.0, -2.0]]), None)
            strategy.advance_speculative(torch.tensor([[1, 0]]), torch.tensor([[[-1.0, 0.0], [0.0, -3.0]]]), 1, False)
            return None, None, [["result"]]

    result = capture(Engine(), "prompt")
    assert [s["token"] for s in result["steps"]] == [0, 1]
    assert [s["margin"] for s in result["steps"]] == [0, 1]
    assert result["steps"][0]["runner"] == 1
    assert GreedySearchLM.advance is advance


def test_scoring_rejects_nan_and_unaligned_outputs():
    data = dict(
        metric="kiwi",
        checkpoint="same",
        data_sha256="same",
        batch_size=1,
        max_length=512,
        device="cuda",
        gpu="gpu",
        scores=[1.0],
    )
    for values in ([1, 2], [], [float("nan")]):
        with pytest.raises(ValueError):
            compare_scoring(data, dict(data, scores=values))
    assert compare_scoring(data, dict(data, scores=[0.9]))["max_absolute_error"] == pytest.approx(0.1)


def test_audio_does_not_average_unstable_transcripts():
    spec = dict(
        model="tiny",
        revision="r",
        data_sha256="a",
        prompt_sha256="p",
        examples=1,
        normalize="none",
        precision="fp32",
        language="en",
        task="transcribe",
        beam_size=1,
        limit=20,
        device="cuda",
    )
    one = dict(comparison=spec, measurements=dict(transcripts={"a": dict(empty=0, capped=0, texts=["hello"], wer=0)}))
    two = deepcopy(one)
    two["comparison"]["batch_size"] = 2
    assert compare_audio(one, two)["text_matches"] == 1
    two["measurements"]["transcripts"]["b"] = {}
    with pytest.raises(ValueError, match="Unstable"):
        compare_audio(one, two)


def report(rate):
    task = dict(
        model="tiny",
        checkpoint="sha",
        revision="rev",
        inputs="dataset",
        profiles=["fp32", "fp16"],
        rates=dict(segments_s=rate),
        quality=dict(max_absolute_error=0.01),
    )
    return dict(commit="abc", environment=dict(gpu="test"), schema=1, tasks=dict(scoring=task))


def test_history_is_paired_by_hardware_and_workload_and_robust_to_outlier():
    other = report(5)
    other["environment"]["gpu"] = "other"
    changed = report(5)
    changed["tasks"]["scoring"]["inputs"] = "other"
    assert not render(report(90), [changed, other])[1]
    text, flags = render(report(90), [report(99), report(100), report(200), other, changed])
    assert flags == ["scoring segments_s"]
    assert "-10.0%" in text
    assert not render(report(95), [report(100)])[1]


def test_registry_profiles_match_invocations_and_pins():
    assert set(REGISTRY) == {"mtp", "translation", "scoring", "audio"}
    for task, spec in REGISTRY.items():
        assert Path(spec["recipe"]).is_file()
        assert re.fullmatch("[a-f0-9]{64}", spec["weights_sha256"])
        assert spec["revision"] is None or re.fullmatch("[a-f0-9]{40}", spec["revision"])
        assert len(spec["profiles"]) == len(commands(task, spec, "model", dict(snapshot="hf", data="data")))


def test_ties_separate_matched_prefix_from_first_decision():
    left, right = trace([1, 2, 3]), trace([1, 3, 2])
    for step in left["results"][0]["steps"]:
        step["margin"] = 0
    pair = compare_trace(left, right)
    assert pair["matched_prefix_ties"] == pair["tied_first_differences"] == 1
    right["results"][0]["steps"][-1]["score"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        compare_trace(left, right)


def test_strict_history_keeps_prior_observations(tmp_path, monkeypatch):
    import json
    from benchmarks.parity.history import main

    current = tmp_path / "summary.json"
    previous = tmp_path / "history.json"
    current.write_text(json.dumps(report(90)))
    previous.write_text(json.dumps([report(100)]))
    monkeypatch.setattr("sys.argv", ["history", str(current), str(previous), "--strict"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert json.loads(previous.read_text()) == [report(100)]


def test_wrong_weights_fail_before_launch(tmp_path, monkeypatch):
    from benchmarks.parity.suite import run_task

    for name in ("config.json", "vocab.json", "model.00.safetensors"):
        (tmp_path / name).write_bytes(b"wrong")
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("launched with wrong weights"))
    with pytest.raises(ValueError, match="differ from registry"):
        run_task("translation", REGISTRY["translation"], dict(model=tmp_path), tmp_path)


def test_dflash_comparison_requires_identity_and_reports_task_regression():
    left, right = trace([1]), trace([1])
    right.update(mode="dflash2", draft=7)
    right["results"][0].update(drafted=7, accepted=4)
    with pytest.raises(ValueError, match="identity"):
        compare_trace(left, right)
    left.update(code={"cart": True}, tokens_s=10)
    right.update(drafter={"config.json": "a"}, code={"cart": False}, tokens_s=20)
    result = compare_trace(left, right)
    assert result["regressions"] == ["cart"]
    assert result["speedup"] == 2
    assert result["acceptance"] == pytest.approx(4 / 7)


def test_code_grading_restores_lines(monkeypatch):
    pytest.importorskip("aiohttp")
    from recipes.codex import benchmark
    from benchmarks.parity.trace import grade_code

    def grade(root, task, log):
        return (root / f"{task}.py").read_text() == "def f():\n    return 3"

    monkeypatch.setattr(benchmark, "grade", grade)
    rows = [{"text": "```python｟newline｠def f():｟newline｠    return 3｟newline｠```"} for _ in benchmark.TASKS]
    assert all(grade_code(rows).values())
