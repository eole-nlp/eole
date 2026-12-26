import json
from fractions import Fraction
import pytest

from eole.config.training import TrainingConfig
from eole.scorers.countdown import Countdown, expression
from recipes.rl.countdown.data import generate


def test_expression():
    assert expression("(8+6)*3", [3, 6, 8]) == 42
    assert expression("8+6*3", [3, 6, 8]) == 26
    assert expression("8/6/3", [3, 6, 8]) == Fraction(4, 9)
    assert expression(" 3 / (2-1) ", [1, 2, 3]) == 3
    assert expression("(2-4)*3", [2, 3, 4]) == -6
    assert expression("2+2+4", [2, 2, 4]) == 8


@pytest.mark.parametrize(
    "text",
    [
        "42",
        "(8+6)*3+0",
        "3+6+6",
        "03+6+8",
        "8//6+3",
        "8**6+3",
        "8+6+3=17",
        "3+6+8\n42",
        "(3+6+8",
        "3+6+8)",
        "3 6+8",
        "3(6+8)",
        "3+-6+8",
        "8+6+3.0",
        "",
        "eval('3+6+8')",
        "(" * 200 + "3+6+8" + ")" * 200,
    ],
)
def test_bad_expression(text):
    assert expression(text, [3, 6, 8]) is None


def test_reward():
    cfg = TrainingConfig(
        rl_algorithm="grpo", rl_num_rollouts=16, rl_reward_metric="COUNTDOWN", rl_group_objective="filtered"
    )
    scorer = Countdown(cfg)
    ref = json.dumps(dict(numbers=[6, 8, 3], target=42))
    assert scorer.compute_score(["3*(6+8)", "3+6+8", "42"], [ref] * 3) == pytest.approx(1 / 3)
    assert expression("4/(2-2)", [2, 2, 4]) is None


def test_disjoint_operand_sets(tmp_path):
    generate(tmp_path)
    seen = set()
    for name in ("probe", "train", "dev", "three", "four"):
        for line in (tmp_path / f"{name}.jsonl").read_text().splitlines():
            task = json.loads(line)
            key = tuple(sorted(task["numbers"]))
            assert key not in seen
            assert 1 <= task["target"] <= 500 and task["target"] not in key
            seen.add(key)


def test_additive_subset():
    from recipes.rl.countdown.data import additive

    assert additive(dict(numbers=[5, 2, 8], target=1))
    assert not additive(dict(numbers=[3, 6, 8], target=42))


def test_followup_ties_prefer_smaller_values(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "recipes/rl/countdown"))
    import followup

    monkeypatch.setattr(followup, "RATES", (5e-7, 2.5e-7))
    monkeypatch.setattr(followup, "BETAS", (0.04, 0.0))
    grid = {(arm, r, b): 10 for arm in followup.ARMS for r in followup.RATES for b in followup.BETAS}
    assert followup.choose(grid) == dict(beta=0.0, rates=dict.fromkeys(followup.ARMS, 2.5e-7))
    grid["grpo", 5e-7, 0.04] = 11
    assert followup.choose(grid) == dict(beta=0.04, rates={"grpo": 5e-7, "filtered": 2.5e-7})
