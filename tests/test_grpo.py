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


def test_first_success():
    from eole.training.grpo import first_success

    rewards = torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    assert first_success(rewards, 3).tolist() == [0, 1, 0, 0, 0, 0]


def test_filtered_config():
    with pytest.raises(ValueError, match="filtered objective"):
        TrainingConfig(rl_group_objective="filtered")
    base = dict(rl_algorithm="grpo", rl_reward_metric="MATH", rl_num_rollouts=2, rl_group_objective="filtered")
    assert TrainingConfig(**base, rl_kl_coef=0.0).rl_group_objective == "filtered"


@pytest.mark.parametrize("rewards,expected", [([0.0, 1.0, 1.0, 0.0], [0.0, -0.5, -0.5, 0.0]), ([0.0] * 4, [0.0] * 4)])
def test_filtered_step_gradient(rewards, expected):
    from types import SimpleNamespace
    from eole.training.grpo import GRPOTrainer, first_success

    calls = []
    logp = torch.full((4, 2), -1.0, requires_grad=True)
    rewards = torch.tensor(rewards)
    answers = [torch.tensor([1, 2])] * 4

    def score(model, prompts, refs):
        return dict(
            token_log_probs=logp, padding_mask=torch.ones(4, 2, dtype=torch.bool), sequence_log_probs=logp.sum(1)
        )

    trainer = SimpleNamespace(
        model=torch.nn.Linear(1, 1),
        samples=[(answers, answers, rewards, first_success(rewards, 2), None, None)],
        _score=score,
        config=SimpleNamespace(rl_num_rollouts=2, rl_group_objective="filtered", rl_sft_coef=0.0, rl_kl_coef=0.0),
        optim=SimpleNamespace(
            amp=False,
            compute_dtype=torch.float32,
            zero_grad=lambda **kwargs: None,
            backward=lambda loss: loss.backward(),
            step=lambda: calls.append("update"),
            advance_step=lambda: calls.append("advance"),
        ),
        gradient_synchronizer=SimpleNamespace(synchronize=lambda: None),
    )
    stats = SimpleNamespace(update=lambda other: None)
    GRPOTrainer._train_step(trainer, [], 1, stats, stats)
    # Loss is the mean token NLL averaged over accepted samples. None: no gradient.
    if any(expected):
        assert logp.grad.sum(1).tolist() == expected
        assert calls == ["update"]
    else:
        assert logp.grad is None
        assert calls == ["advance"]


def test_empty_batch_advances_schedule_without_adam_update():
    from eole.utils.optimizers import Optimizer

    weight = torch.nn.Parameter(torch.ones(1))
    adam = torch.optim.AdamW([weight], lr=0.1)
    opt = Optimizer(adam, 0.1, use_amp=False)
    weight.grad = torch.ones_like(weight)
    opt.step()
    before = weight.detach().clone()
    opt.zero_grad(set_to_none=True)
    opt.advance_step()
    assert opt.training_step == 3
    assert adam.state[weight]["step"].item() == 1
    torch.testing.assert_close(weight, before)


def test_filtered_kl_requires_reference():
    args = dict(
        rl_algorithm="grpo",
        rl_reward_metric="COUNTDOWN",
        rl_num_rollouts=2,
        rl_group_objective="filtered",
        rl_kl_coef=0.04,
    )
    with pytest.raises(ValueError, match="rl_reference_model"):
        TrainingConfig(**args)
    assert TrainingConfig(**args, rl_reference_model="warm").rl_kl_coef == 0.04


@pytest.mark.parametrize("selection", [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
def test_filtered_kl_matches_grpo_including_rejected_samples(selection):
    from eole.training.grpo import filtered_loss

    current = torch.tensor([[-2.0, -1.0], [-1.0, 0.0], [-0.5, -1.0]], requires_grad=True)
    ref = torch.full_like(current, -1.5, requires_grad=True)
    mask = current.ne(0)
    chosen = torch.tensor(selection)

    def loss(sl, beta):
        lp = current[sl]
        out = dict(token_log_probs=lp, sequence_log_probs=lp.sum(1), padding_mask=mask[sl])
        return filtered_loss(out, chosen[sl], sum(selection), len(lp) / len(current), ref[sl], beta)

    # Uneven microbatches must give rejected responses the same KL weight as accepted ones.
    delta = sum(loss(sl, 0.04) - loss(sl, 0) for sl in [slice(1), slice(1, None)])
    grpo = clipped_loss(current, current.detach(), mask, torch.zeros(3), 0.2, ref, 0.04)
    torch.testing.assert_close(delta, grpo)
    grad = torch.autograd.grad(delta, current)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(grpo, current)[0])
    assert grad[1, 0] != 0 and grad[1, 1] == 0
    assert torch.autograd.grad(grpo, ref, allow_unused=True)[0] is None
