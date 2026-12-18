from unittest.mock import Mock

import pytest

from benchmarks.translation.measure import digest, measure
from benchmarks.translation.prepare import examples
from benchmarks.translation.report import render
from benchmarks.translation.run import artifacts


def test_freeze_examples():
    assert examples(["È", "Hi"], ["Yes", "Hello"], 1) == [{"id": 0, "source": "È", "reference": "Yes"}]
    for src, ref in [([], []), (["a"], []), (["a"], [" "])]:
        with pytest.raises(ValueError):
            examples(src, ref)
    with pytest.raises(ValueError):
        examples(["a"], ["b"], 2)


def test_weight_identity(tmp_path):
    with pytest.raises(ValueError):
        artifacts(tmp_path)
    path = tmp_path / "model.bin"
    path.write_bytes(b"a")
    before = digest(artifacts(tmp_path))
    path.write_bytes(b"b")
    assert before != digest(artifacts(tmp_path))


def profile(generate, sync):
    texts = ["This is sentence one", "This is sentence two", "This is sentence three"]
    corpus = {"examples": examples(texts, texts)}
    return measure(
        generate,
        [[0], [1], [2]],
        lambda ids: texts[ids[0]],
        corpus,
        batch_size=2,
        limit=2,
        warmups=1,
        repeats=2,
        tokenize="13a",
        synchronize=sync,
    )


def test_batch_timing(monkeypatch):
    clock = iter([0, 100, 100, 101, 101, 103, 103, 104, 104, 106])
    monkeypatch.setattr("benchmarks.translation.measure.perf_counter", lambda: next(clock))
    sync = Mock()
    result = profile(lambda batch: batch, sync)
    assert sync.call_count == 10
    assert result["warmup_seconds"] == [100]
    assert result["median_sentences_s"] == 1
    assert result["batch_p95_ms"] == 2000
    assert result["runs"][0]["batch_seconds"] == [1, 2]
    output = next(iter(result["translations"].values()))
    assert output["bleu"] == pytest.approx(100)
    assert output["chrf"] == pytest.approx(100)
    assert "tok:13a" in output["bleu_signature"]
    assert output["at_cap"] == 0


@pytest.mark.parametrize("generate", [lambda b: [], lambda b: [[1, 2, 3]] * len(b)])
def test_bad_engine_output(generate):
    with pytest.raises(ValueError):
        profile(generate, Mock())


def test_comparison_guards():
    spec = dict(
        dataset="sample",
        source="en",
        target="de",
        examples=3,
        model="test",
        device="cpu",
        precision="fp32",
        batch_size=2,
    )
    a = dict(engine="one", comparison=spec, peak_device_mib=None, measurements=profile(lambda b: b, Mock()))
    b = dict(a, engine="two")
    assert "| two |" in render([a, b])
    with pytest.raises(ValueError, match="Duplicate"):
        render([a, a])
    with pytest.raises(ValueError, match="batch_size"):
        render([a, dict(b, comparison=dict(spec, batch_size=4))])
    changed = Mock(side_effect=[[[0], [1]], [[0], [1]], [[2]], [[0], [2]], [[1]]])
    with pytest.raises(ValueError, match="different outputs"):
        render([dict(b, measurements=profile(changed, Mock()))])
