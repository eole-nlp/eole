import math
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models

from eole.config.training import TrainingConfig
from eole.training.preference import Pairs, preference_loss


def test_preference_gradient_and_reference():
    policy = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
    ref = policy.detach().clone().requires_grad_()
    loss, margin = preference_loss(policy, ref, 0.2)
    assert loss.item() == pytest.approx(2 * math.log(2))
    assert not margin.any()
    loss.backward()
    assert ref.grad is None
    torch.testing.assert_close(policy.grad, torch.tensor([-0.1, -0.1, 0.1, 0.1]))
    assert preference_loss(policy - policy.grad, ref, 0.2)[0] < loss


def test_pair_boundaries_and_partial_batch(tmp_path):
    tok = Tokenizer(models.WordLevel({"user: Q\n": 1, "assistant:": 2, "Y": 3, "N": 4}))
    file = tmp_path / "pairs.jsonl"
    file.write_text('{"prompt":"Q","chosen":"Y","rejected":"N"}\n' * 3)
    spec = SimpleNamespace(max_completion_length=2, max_length=3)
    pairs = Pairs(file, 2, tok, "cpu", 5, spec, False, pad=0)
    for _ in range(2):
        batches = [b["pairs"] for b, _ in pairs]
        assert list(map(len, batches)) == [2, 1]
        assert [x.tolist() for x in batches[0][0]] == [[1, 2], [3, 5], [4, 5]]
    spec.max_length = 2
    with pytest.raises(ValueError, match="exceeds"):
        list(pairs)


def test_dpo_config():
    args = dict(rl_algorithm="dpo", batch_type="sents")
    with pytest.raises(ValueError, match="rl_reference_model"):
        TrainingConfig(**args)
    config = TrainingConfig(**args, rl_reference_model="base")
    assert config.dpo_beta == 0.1
    with pytest.raises(ValueError, match="DPO early stopping"):
        TrainingConfig(**args, rl_reference_model="base", early_stopping=2)
    with pytest.raises(ValueError):
        TrainingConfig(**args, rl_reference_model="base", dpo_beta=0)
