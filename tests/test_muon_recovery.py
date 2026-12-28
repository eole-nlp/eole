"""Exercise both halves of Muon through real trainer checkpoints."""

import json

import pytest
import torch
from safetensors.torch import load_file

from eole import TrainingPipeline
from eole.training.worker import prepare_trainer
from tests.recovery_utils import recipe, tokenizer


@pytest.fixture(autouse=True)
def conversations(tmp_path):
    tokenizer(tmp_path)
    (tmp_path / "sft.jsonl").write_text(
        "".join(
            json.dumps(dict(messages=[dict(role="user", content="q"), dict(role="assistant", content=word)])) + "\n"
            for word in ("one", "two", "three")
        )
    )


def pipeline(root, output, tied=False, frozen=False, dtype="fp32"):
    cfg = recipe(root, "sft", output)
    cfg["model"]["share_decoder_embeddings"] = tied
    cfg["model"]["embeddings"]["freeze_word_vecs_dec"] = frozen
    cfg["training"].update(
        optim="muon",
        compute_dtype=dtype,
        reset_optim="none",
        rl_ordered_stream=True,
        decay_method="rsqrt",
        warmup_steps=2,
        max_grad_norm=0.1,
        save_checkpoint_steps=10,
        valid_steps=10,
    )
    return TrainingPipeline(cfg)


@pytest.mark.parametrize(
    "tied,frozen,dtype",
    [(True, False, "fp32"), (False, False, "fp32"), (False, True, "fp32"), (True, False, "bf16")],
)
def test_muon_exact_resume(tmp_path, tied, frozen, dtype):
    full = pipeline(tmp_path, "full", tied, frozen, dtype).train(train_steps=20)
    split = pipeline(tmp_path, "split", tied, frozen, dtype)
    partial = split.train(train_steps=10)
    saved = torch.load(partial.checkpoint / "optimizer.pt", weights_only=True)
    muon, adam = saved["optimizer"]
    assert saved["training_step"] == saved["decay_step"] == 11
    assert muon["state"] and all("momentum_buffer" in state for state in muon["state"].values())
    if dtype == "bf16":
        assert any("kahan_comp" in state for state in muon["state"].values())
    assert adam["state"] and all({"exp_avg", "exp_avg_sq"} <= state.keys() for state in adam["state"].values())
    resumed = split.resume(partial.checkpoint, mode="exact", train_steps=20)
    expected = torch.load(full.checkpoint / "optimizer.pt", weights_only=True)
    actual = torch.load(resumed.checkpoint / "optimizer.pt", weights_only=True)
    # Muon groups include a string-valued adjust_lr_fn, unsupported by assert_close.
    for left, right in zip(expected["optimizer"], actual["optimizer"], strict=True):
        assert left.pop("param_groups") == right.pop("param_groups")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        load_file(resumed.checkpoint / "model.00.safetensors"),
        load_file(full.checkpoint / "model.00.safetensors"),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("mode", ["none", "all", "states", "keep_states"])
def test_muon_reset_modes(tmp_path, mode):
    checkpoint = pipeline(tmp_path, "base").train(train_steps=2).checkpoint
    saved = torch.load(checkpoint / "optimizer.pt", weights_only=True)
    config = pipeline(tmp_path, "next").config
    config.training.train_from = str(checkpoint)
    config.training.reset_optim = mode
    config.training.weight_decay = 0.07
    _, trainer = prepare_trainer(config, -1)
    restored = trainer.optim.state_dict()
    continued = mode in ("none", "states")
    assert restored["training_step"] == restored["decay_step"] == (3 if continued else 1)
    for before, after in zip(saved["optimizer"], restored["optimizer"], strict=True):
        assert before["state"]
        expected = before["state"] if mode in ("none", "keep_states") else {}
        torch.testing.assert_close(after["state"], expected, atol=0, rtol=0)
        original = before["param_groups"][0]["weight_decay"]
        assert after["param_groups"][0]["weight_decay"] == (original if continued else 0.07)
