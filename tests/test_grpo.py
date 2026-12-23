import torch
import pytest
from eole.training.grpo import advantages, clipped_loss
from eole.config.training import TrainingConfig


def test_groups():
    with pytest.raises(ValueError, match="two rollouts"):
        TrainingConfig(rl_algorithm="grpo", rl_reward_metric="MATH")
    adv = advantages(torch.tensor([0.0, 2.0, 3.0, 3.0]), 2)
    torch.testing.assert_close(adv, torch.tensor([-1.0, 1.0, 0.0, 0.0]))


def test_clipping_and_kl():
    old = torch.zeros(2, 2, requires_grad=True)
    ref = torch.full((2, 2), -0.5, requires_grad=True)
    mask = torch.tensor([[True, False], [True, True]])
    adv = torch.tensor([1.0, -1.0])
    current = torch.tensor([[0.8, 0.2], [-0.8, 0.0]], requires_grad=True)
    loss = clipped_loss(current, old, mask, adv, 0.2)
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[0.0, 0.0], [0.0, 0.25]]))
    assert old.grad is None
    penalty = clipped_loss(current, old, mask, adv, 0.2, ref, 0.1)
    assert penalty > loss
    penalty.backward()
    assert ref.grad is None


def test_rewarded_action_increases():
    logits = torch.zeros(2, requires_grad=True)
    lp = logits.log_softmax(0)[:, None]
    clipped_loss(lp, lp.detach(), torch.ones_like(lp, dtype=torch.bool), torch.tensor([1.0, -1.0]), 0.2).backward()
    assert logits.grad[0] < 0 < logits.grad[1]


def test_gold_coefficient():
    with pytest.raises(ValueError, match="requires GRPO"):
        TrainingConfig(rl_sft_coef=0.1)
    cfg = TrainingConfig(rl_algorithm="grpo", rl_reward_metric="MATH", rl_num_rollouts=2, rl_sft_coef=0.1)
    assert cfg.rl_sft_coef == 0.1


def test_gold_gradient_across_batches():
    from types import SimpleNamespace
    from eole.training.grpo import GRPOTrainer

    weight = torch.tensor(1.0, requires_grad=True)
    lengths = []

    def score(model, prompts, refs):
        lengths.append(len(refs))
        return {"sequence_log_probs": -weight * torch.stack([x.sum() for x in refs])}

    trainer = SimpleNamespace(
        model=None,
        _score=score,
        config=SimpleNamespace(rl_sft_coef=0.1, rl_score_batch_size=1),
        rl_loss_compute=SimpleNamespace(padding_idx=0),
        optim=SimpleNamespace(amp=False, compute_dtype=torch.float32, backward=lambda loss: loss.backward()),
    )
    batches = [
        {"src": torch.tensor([[5, 1], [6, 2]]), "tgt": torch.tensor([[1, 0], [2, 3]])},
        {"src": torch.tensor([[7, 4]]), "tgt": torch.tensor([[4, 0]])},
    ]
    assert GRPOTrainer._backward_gold(trainer, batches) == pytest.approx(2.5)
    assert weight.grad.item() == pytest.approx(0.25)
    assert lengths == [1, 1, 1]
