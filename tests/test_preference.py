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
        TrainingConfig(**args, rl_reference_model="base", early_stopping=2, early_stopping_criteria="ppl")
    with pytest.raises(ValueError):
        TrainingConfig(**args, rl_reference_model="base", dpo_beta=0)


@pytest.mark.parametrize("criterion", [None, "dpo_loss", "reward_margin", ["preference_accuracy"]])
def test_dpo_stopping_directions(criterion):
    from eole.training.earlystopping import scorers_from_config
    from eole.training.statistics import Statistics

    cfg = TrainingConfig(
        rl_algorithm="dpo", rl_reference_model="base", early_stopping=2, early_stopping_criteria=criterion
    )
    (scorer,) = scorers_from_config(SimpleNamespace(training=cfg))
    name = "preference_accuracy" if isinstance(criterion, list) else criterion or "dpo_loss"
    scorer.update(Statistics(computed_metrics={name: 0.5}))
    assert scorer.is_improving(Statistics(computed_metrics={name: 0.4 if name == "dpo_loss" else 0.6}))


@pytest.mark.parametrize("criterion", ["accuracy", "BLEU", [], ["dpo_loss", "reward_margin"]])
def test_reject_invalid_criteria(criterion):
    with pytest.raises(ValueError, match="DPO early stopping"):
        TrainingConfig(
            rl_algorithm="dpo", rl_reference_model="base", early_stopping=2, early_stopping_criteria=criterion
        )


def test_dpo_requires_validation_only_for_selection(tmp_path):
    from eole.training.preference import DPO

    objective = object.__new__(DPO)
    objective.tokenizer, objective.device, objective.eos = None, "cpu", 2
    objective.pad = 0
    data = {"train": SimpleNamespace(path_src=tmp_path / "train", path_tgt=None)}
    cfg = SimpleNamespace(
        data=data,
        training=TrainingConfig(rl_algorithm="dpo", rl_reference_model="base"),
        transforms_configs=SimpleNamespace(sft_tokenize=None),
    )
    assert objective.datasets(cfg)[1] is None
    cfg.training.early_stopping = 2
    with pytest.raises(ValueError, match="valid preference"):
        objective.datasets(cfg)
    data["valid"] = SimpleNamespace(path_src=tmp_path / "valid", path_tgt=None)
    data["valid"].path_src.write_text("   \n")
    with pytest.raises(ValueError, match="Empty DPO validation"):
        objective.datasets(cfg)
    with pytest.raises(ValueError, match="Empty DPO validation"):
        objective.validate(None, [], 1)
