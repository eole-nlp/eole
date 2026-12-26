"""Resume before and after the partial batch at the end of an epoch."""

import json

import pytest

from eole import TrainingPipeline
from eole.training.trainer import Trainer
from eole.training.trainer_rl import RLTrainer
from tests.recovery_utils import assert_same_checkpoint, base_model, recipe


@pytest.mark.parametrize("name", ["sft", "decoder"])
@pytest.mark.parametrize("stop_step", [1, 3])
def test_conversation_resume(tmp_path, name, stop_step, monkeypatch):
    base_model(tmp_path)
    (tmp_path / f"{name}.jsonl").write_text(
        "".join(
            json.dumps(dict(messages=[dict(role="user", content=q), dict(role="assistant", content="yes")])) + "\n"
            for q in ["one", "two", "three", "four", "five"]
        )
    )

    def pipeline(output):
        cfg = recipe(tmp_path, name, output)
        cfg["training"].update(
            rl_ordered_stream=True,
            batch_size=2,
            accum_count=[2],
            dropout=[0.3],
            decay_method="rsqrt",
            warmup_steps=1,
            rl_gen_max_length=4,
        )
        return TrainingPipeline(cfg)

    rows, samples = [], []
    trainer = Trainer if name == "sft" else RLTrainer
    step = trainer._train_step
    rollout = RLTrainer._rollout

    def observe(self, batches, *args, **kwargs):
        rows.extend(list(b["cid_line_number"]) for b in batches)
        return step(self, batches, *args, **kwargs)

    def sample(self, batch):
        result = rollout(self, batch)
        samples.append([answer.tolist() for answer in result[1]])
        return result

    monkeypatch.setattr(trainer, "_train_step", observe)
    monkeypatch.setattr(RLTrainer, "_rollout", sample)
    full = pipeline("full").train(train_steps=4)
    expected_rows, expected_samples = rows.copy(), samples.copy()
    assert rows == [[0, 1], [2, 3], [4], [0, 1], [2, 3], [4], [0, 1], [2, 3]]
    if name == "decoder":
        assert samples
    rows.clear()
    samples.clear()
    split = pipeline("split")
    partial = split.train(train_steps=stop_step)
    actual = split.resume(partial.checkpoint, mode="exact", train_steps=4)
    assert rows == expected_rows
    assert samples == expected_samples
    assert_same_checkpoint(full.checkpoint, actual.checkpoint)
