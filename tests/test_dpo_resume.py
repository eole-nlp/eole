import json
from types import SimpleNamespace

import pytest

from eole import TrainingPipeline
from eole.training.preference import Pairs
from tests.recovery_utils import assert_same_checkpoint, base_model, recipe


def test_read_ahead_does_not_commit(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text("1\n2\n3\n4\n5\n")
    pairs = Pairs(path, 2, None, "cpu", 2, SimpleNamespace(), True, pad=0)
    pairs.encode = lambda row: row
    stream = iter(pairs)
    first, _ = next(stream)
    next(stream)
    next(stream)
    pairs.commit(first)
    assert next(iter(pairs))[0]["pairs"] == [3, 4]


def test_dpo_exact_resume(tmp_path, monkeypatch):
    base_model(tmp_path)
    path = tmp_path / "dpo.jsonl"
    path.write_text(
        "".join(
            json.dumps(dict(prompt=q, chosen="yes", rejected="no")) + "\n"
            for q in ["one", "two", "three", "four", "five"]
        )
    )
    seen = []
    encode = Pairs.encode

    def track(self, row):
        if self.repeat:
            seen.append(row["prompt"])
        return encode(self, row)

    monkeypatch.setattr(Pairs, "encode", track)

    def pipeline(output):
        cfg = recipe(tmp_path, "dpo", output)
        cfg["training"].update(batch_size=2, early_stopping=10)
        return TrainingPipeline(cfg)

    events = []
    full = pipeline("full").train(train_steps=6, on_progress=events.append)
    assert seen == ["one", "two", "three", "four", "five"] * 2
    seen.clear()
    split = pipeline("split")
    partial = split.train(train_steps=2)
    assert seen == ["one", "two", "three", "four"]
    remaining = []
    actual = split.resume(partial.checkpoint, mode="exact", train_steps=6, on_progress=remaining.append)
    assert seen == ["one", "two", "three", "four", "five"] * 2
    assert [e.training_metrics for e in remaining] == [e.training_metrics for e in events[2:]]
    assert [e.validation_metrics for e in remaining] == [e.validation_metrics for e in events[2:]]
    assert actual.best_step == full.best_step
    assert_same_checkpoint(full.checkpoint, actual.checkpoint)
    for file in (path, tmp_path / "tokenizer.json", tmp_path / "base/step_1/config.json"):
        original = file.read_bytes()
        file.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="unchanged data"):
            split.resume(actual.checkpoint, mode="exact", train_steps=7)
        file.write_bytes(original)


def test_exact_resume_keeps_best_and_remaining_patience(tmp_path):
    base_model(tmp_path)
    (tmp_path / "dpo.jsonl").write_text('{"prompt":"one","chosen":"yes","rejected":"no"}\n')
    cfg = recipe(tmp_path, "dpo", "split")
    cfg["training"].update(learning_rate=0.0, early_stopping=2, early_stopping_criteria="preference_accuracy")
    pipeline = TrainingPipeline(cfg)
    partial = pipeline.train(train_steps=2)
    result = pipeline.resume(partial.checkpoint, mode="exact", train_steps=5)
    assert result.stopped_early and result.step == 3 and result.best_step == 1
    assert result.best_checkpoint == partial.best_checkpoint
    assert result.best_checkpoint.is_dir()
