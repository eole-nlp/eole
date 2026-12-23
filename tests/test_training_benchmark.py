"""Fixed work and strong-scaling accounting for the packed training benchmark."""

import copy

import numpy as np
import pytest
from tokenizers import Tokenizer, models

from benchmarks.training.run import compare, read_tokens, summarize, windows


def test_tokenize_documents(tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"one": 1, "two": 2}))
    path = tmp_path / "train"
    path.write_text("one\n\ntwo\n")
    assert read_tokens(path, tokenizer, 3, 0).tolist() == [1, 3, 2, 3]
    with pytest.raises(ValueError, match="padding"):
        read_tokens(path, tokenizer, 3, 2)


def test_same_targets_across_rank_counts():
    ids = np.arange(1, 20)
    for step in (0, 1, 2):
        src, tgt = windows(ids, step, 4, 3, 0, 1)
        assert np.array_equal(tgt.ravel(), ids[(np.arange(12) + 12 * step + 1) % 19])
        pairs = [windows(ids, step, 4, 3, r, 2) for r in range(2)]
        for expected, parts in zip((src, tgt), zip(*pairs)):
            assert np.array_equal(expected, np.concatenate(parts))
    with pytest.raises(ValueError, match="divide"):
        windows(ids, 0, 3, 3, 0, 2)


def test_slow_rank_sets_global_throughput():
    a = dict(
        updates_s=[1, 1], input_s=[0.1, 0.3], save_s=3, resume_s=1, peak_allocated_bytes=100, peak_reserved_bytes=200
    )
    b = dict(a, updates_s=[1, 3], resume_s=2, peak_allocated_bytes=120)
    result = summarize([a, b], 128)
    assert result["measured_targets"] == 256
    assert result["targets_per_second"] == 64
    assert result["mean_update_s"] == 2
    assert result["mean_input_s"] == pytest.approx(0.2)
    assert result["peak_allocated_bytes"] == 120
    assert result["resume_s"] == 2
    with pytest.raises(ValueError, match="Incomplete"):
        summarize([a, dict(b, updates_s=[1])], 128)


def test_scaling_requires_matching_single_gpu_baseline():
    report = dict(
        workload={"length": 4096},
        microbatch=1,
        torch="t",
        cuda="c",
        packages={},
        benchmark_sha256="hash",
        ranks=[{}, {}],
        summary=dict(targets_per_second=180),
    )
    base = copy.deepcopy(report)
    base.update(ranks=[{}], summary=dict(targets_per_second=100))
    compare(report, base)
    assert report["summary"]["speedup"] == 1.8
    assert report["summary"]["efficiency"] == 0.9
    for changes in (dict(ranks=[{}, {}]), dict(workload={}), dict(microbatch=2), dict(torch="other")):
        with pytest.raises(ValueError, match="baseline"):
            compare(report, dict(base, **changes))
