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
    assert GRPOTrainer._backward_gold(trainer, batches) == pytest.approx((2.5, 4))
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
        counters=dict(
            collected_groups=0, generated_responses=0, schedule_steps=0, applied_updates=0, skipped_updates=0
        ),
        collection_update=1,
        samples=[(answers, answers, rewards, first_success(rewards, 2), None, None)],
        _score=score,
        config=SimpleNamespace(rl_num_rollouts=2, rl_group_objective="filtered", rl_sft_coef=0.0, rl_kl_coef=0.0),
        optim=SimpleNamespace(
            amp=False,
            compute_dtype=torch.float32,
            zero_grad=lambda **kwargs: None,
            backward=lambda loss: loss.backward(),
            step_and_check=lambda: calls.append("update") or True,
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
    from eole.training.optimizers import Optimizer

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


def test_rollout_buckets_restore_prompt_and_behavior_order(monkeypatch):
    from types import SimpleNamespace
    from eole.training import grpo

    calls = []

    def sample(model, ids, count, pad, eos, limit):
        rows = ids.expand(count, -1)
        assert not rows.eq(pad).any()
        calls.append(tuple(rows.shape))
        return [(row[-1:], -row[-1:].float()) for row in rows]

    monkeypatch.setattr(grpo, "cached_group", sample)
    trainer = SimpleNamespace(
        replica=None, model=torch.nn.Linear(1, 1), config=SimpleNamespace(rl_rollout_batch_size=2, rl_gen_max_length=8)
    )
    prompts = [torch.tensor(row) for row in ([2, 3], [2, 3, 4], [2, 5], [2, 6])]
    answers = grpo.GRPOTrainer._generate(trainer, prompts, 0, 1)
    assert calls == [(2, 2), (1, 2), (1, 3)]
    assert torch.cat(answers).tolist() == [3, 4, 5, 6]
    assert torch.cat(trainer.behavior).tolist() == [-3, -4, -5, -6]


@pytest.mark.parametrize("peer_signal", [False, True])
def test_distributed_flat_rank_participates_and_follows_global_signal(monkeypatch, peer_signal):
    from types import SimpleNamespace
    from eole.training.grpo import GRPOTrainer

    def reduce(signal, op):
        assert op == torch.distributed.ReduceOp.MAX and signal.item() == 0
        signal.fill_(int(peer_signal))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    events = []
    lp = torch.ones(2, 1, requires_grad=True)
    rows = [torch.ones(1)] * 2
    trainer = SimpleNamespace(
        model=torch.nn.Linear(1, 1),
        counters=dict(
            collected_groups=0, generated_responses=0, schedule_steps=0, applied_updates=0, skipped_updates=0
        ),
        collection_update=1,
        samples=[(rows, rows, torch.zeros(2), torch.zeros(2), lp.detach(), None)],
        config=SimpleNamespace(
            rl_num_rollouts=2, rl_group_objective="grpo", rl_sft_coef=0.0, rl_kl_coef=0.0, rl_clip=0.2
        ),
        optim=SimpleNamespace(
            amp=False,
            compute_dtype=torch.float32,
            zero_grad=lambda **kw: None,
            backward=lambda loss: loss.backward(),
            step_and_check=lambda: events.append("step") or True,
            advance_step=lambda: events.append("skip"),
        ),
        gradient_synchronizer=SimpleNamespace(synchronize=lambda: events.append("sync")),
        _score=lambda *args: dict(token_log_probs=lp, padding_mask=torch.ones_like(lp, dtype=torch.bool)),
    )
    stats = SimpleNamespace(update=lambda _: None)
    GRPOTrainer._train_step(trainer, [], 1, stats, stats)
    assert lp.grad is not None and not lp.grad.any()
    assert events == ["sync", "step" if peer_signal else "skip"]


def test_amp_overflow_counts_as_skipped():
    from eole.training.optimizers import Optimizer

    weight = torch.nn.Parameter(torch.ones(1))
    opt = Optimizer(torch.optim.AdamW([weight]), 0.1)
    opt._scaler = torch.amp.GradScaler("cpu")
    opt.backward(weight.sum() * float("inf"))
    assert not opt.step_and_check()
    assert opt.training_step == 2 and weight.item() == 1
    opt.zero_grad()
    opt.backward(weight.sum())
    assert opt.step_and_check()
    assert opt.training_step == 3 and weight.item() < 1
