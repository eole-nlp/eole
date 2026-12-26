"""Reproduce sampled responses across a collection boundary."""

import json

import pytest
import torch

from eole import TrainingPipeline
from eole.training.grpo import GRPOTrainer
from tests.recovery_utils import assert_same_checkpoint, base_model, recipe


def setup_grpo(tmp_path, output, **options):
    cfg = recipe(tmp_path, "grpo", output)
    cfg["training"].update(
        rl_ordered_stream=True,
        rl_reward_metric="CHRF",
        rl_kl_coef=0.0,
        rl_num_rollouts=2,
        rl_rollout_batch_size=2,
        rl_updates_per_group=2,
        rl_gen_max_length=4,
        decay_method="rsqrt",
        warmup_steps=1,
    )
    cfg["training"].update(options)
    return TrainingPipeline(cfg)


def prompts(tmp_path):
    base_model(tmp_path)
    (tmp_path / "grpo.jsonl").write_text(
        "".join(
            json.dumps(dict(messages=[dict(role="user", content=q), dict(role="assistant", content="yes")])) + "\n"
            for q in ["one", "two", "three"]
        )
    )


def test_grpo_boundary_recovery(tmp_path, monkeypatch):
    prompts(tmp_path)
    samples = []
    rollout = GRPOTrainer._rollout

    def controlled(self, batch):
        prompts, answers, rewards = rollout(self, batch)
        samples.append(([x.tolist() for x in prompts], [x.tolist() for x in answers]))
        # Keep real sampling, freeze only the reward sequence for a predictable flat group.
        rewards[:] = 0
        if batch["cid_line_number"][0] != 1:
            rewards[0] = 1
        return prompts, answers, rewards

    monkeypatch.setattr(GRPOTrainer, "_rollout", controlled)
    events = []
    full = setup_grpo(tmp_path, "full").train(train_steps=6, on_progress=events.append)
    assert len(samples) == 3
    expected = samples.copy()
    samples.clear()
    split = setup_grpo(tmp_path, "split")
    partial = split.train(train_steps=4)
    remaining = []
    actual = split.resume(partial.checkpoint, mode="exact", train_steps=6, on_progress=remaining.append)
    assert samples == expected
    assert [e.learning_rate for e in remaining] == [e.learning_rate for e in events[4:]]
    counts = dict(collected_groups=3, generated_responses=6, schedule_steps=6, applied_updates=4, skipped_updates=2)
    for k, v in counts.items():
        assert events[-1].training_metrics[k] == remaining[-1].training_metrics[k] == v
    assert_same_checkpoint(full.checkpoint, actual.checkpoint)
    mid = setup_grpo(tmp_path, "mid").train(train_steps=1)
    state = json.loads((mid.checkpoint / "recovery.json").read_text())
    assert state["grpo"]["collection_update"] == 1
    with pytest.raises(ValueError, match="mid-collection"):
        setup_grpo(tmp_path, "mid").resume(mid.checkpoint, mode="exact", train_steps=2)


@pytest.mark.parametrize("extra", [dict(rl_kl_coef=0.02), dict(rl_sft_coef=0.5)])
def test_flat_group_with_auxiliary_signal(tmp_path, monkeypatch, extra):
    prompts(tmp_path)
    rollout = GRPOTrainer._rollout

    def flat(self, batch):
        prompts, answers, rewards = rollout(self, batch)
        return prompts, answers, torch.zeros_like(rewards)

    monkeypatch.setattr(GRPOTrainer, "_rollout", flat)
    events = []
    result = setup_grpo(tmp_path, "aux", **extra).train(train_steps=2, on_progress=events.append)
    assert events[-1].training_metrics["applied_updates"] == 2
    assert events[-1].training_metrics["skipped_updates"] == 0
    assert torch.load(result.checkpoint / "optimizer.pt", weights_only=True)["optimizer"]["state"]
