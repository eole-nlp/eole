from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from eole import TrainingPipeline
from eole.training.optimizers import Optimizer
from tests.recovery_utils import base_model, recipe


@pytest.mark.parametrize("mode", ["none", "all", "states", "keep_states"])
def test_first_update(tmp_path, monkeypatch, mode):
    base_model(tmp_path)
    checkpoint = tmp_path / "base/step_1"
    saved = torch.load(checkpoint / "optimizer.pt", weights_only=True)
    cfg = recipe(tmp_path, "sft", "run")
    cfg["training"].update(
        train_from=str(checkpoint),
        reset_optim=mode,
        learning_rate=0.001,
        weight_decay=0.07,
        adam_beta1=0.8,
        adam_beta2=0.95,
        adam_eps=1e-6,
    )
    updates = []
    step = Optimizer.step

    def observe(self):
        updates.append((deepcopy(self.state_dict()), self.learning_rate()))
        step(self)

    monkeypatch.setattr(Optimizer, "step", observe)
    continued = mode in ("none", "states")
    target = 2 if continued else 1
    TrainingPipeline(cfg).train(train_steps=target)
    [(before, lr)] = updates
    assert before["training_step"] == before["decay_step"] == target
    assert lr == pytest.approx(1e-5 if continued else 0.001)
    fresh = dict(weight_decay=0.07, eps=1e-6)
    for group, original in zip(before["optimizer"]["param_groups"], saved["optimizer"]["param_groups"], strict=True):
        # Optimi stores the two betas separately.
        betas = dict(betas=(0.8, 0.95)) if "betas" in group else dict(beta1=0.8, beta2=0.95)
        for key, value in (fresh | betas).items():
            assert group[key] == (original[key] if continued else value)
    assert saved["optimizer"]["state"]
    expected = saved["optimizer"]["state"] if mode in ("none", "keep_states") else {}
    torch.testing.assert_close(before["optimizer"]["state"], expected, atol=0, rtol=0)
    after = torch.load(tmp_path / f"run/step_{target}/optimizer.pt", weights_only=True)
    assert after["training_step"] == after["decay_step"] == target + 1
    assert after["optimizer"]["state"]


def test_scaler_follows_moments():
    saved = dict(training_step=7, decay_step=5, optimizer={}, scaler={"scale": 512})
    metadata = dict(optim=saved, config=SimpleNamespace(training=SimpleNamespace(optim="adamw")))
    for mode in ("states", "keep_states"):
        state, _ = Optimizer._process_checkpoint(metadata, SimpleNamespace(reset_optim=mode, optim="adamw"))
        assert ("scaler" in state) == (mode == "keep_states")
        assert state["decay_step"] == (5 if mode == "states" else 1)


def test_keep_states_requires_same_optimizer(tmp_path):
    base_model(tmp_path)
    cfg = recipe(tmp_path, "sft", "run")
    cfg["training"].update(train_from=str(tmp_path / "base/step_1"), reset_optim="keep_states", optim="sgd")
    with pytest.raises(ValueError, match="keep_states.*adamw.*sgd"):
        TrainingPipeline(cfg).train(train_steps=1)


@pytest.mark.parametrize("mode", ["restart", "exact"])
def test_resume_rejects_keep_states(tmp_path, mode):
    base_model(tmp_path)
    cfg = recipe(tmp_path, "sft", "run")
    cfg["training"]["reset_optim"] = "keep_states"
    with pytest.raises(ValueError, match="keep_states"):
        TrainingPipeline(cfg).resume(tmp_path / "base/step_1", mode=mode, train_steps=2)
