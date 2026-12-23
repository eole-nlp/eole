from types import SimpleNamespace
import pytest
from eole.scorers.math_answer import answer, MathAnswer


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "42 or 43",
        "#### 4\n#### 42",
        "#### 42\ntext",
        "1,23",
        "1/0",
        "1e9999",
        "NaN",
        "42+0",
        "9" * 500,
        "x #### 42",
        "1.2/3",
    ],
)
def test_invalid_answer(bad):
    assert answer(bad) is None


def test_exact_reward():
    assert answer("reason\n#### -1,200") == -1200
    assert answer(".5") == answer("1/2") == answer("50%")
    metric = MathAnswer(SimpleNamespace(training=SimpleNamespace(rl_format_weight=0.1)))
    assert metric.compute_score(["2"], ["#### 2"]) == 0.9
    assert metric.compute_score(["#### 3"], ["2"]) == 0.1
    assert metric.compute_score(["#### 2/4"], [".5"]) == 1
    with pytest.raises(ValueError):
        metric.compute_score(["bad"], ["bad"])


def test_unmarked_list_of_guesses_is_invalid():
    assert answer("1\n2\n3") is None
