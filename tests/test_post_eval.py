import runpy
from pathlib import Path


def test_eval_uses_token_and_example_denominators():
    summarize = runpy.run_path(str(Path(__file__).parents[1] / "recipes/rl/evaluate.py"))["summarize"]
    rows = [
        dict(length=1, correct=True, reward=100, entropy_sum=3, log_ratio_sum=2),
        dict(length=3, correct=False, reward=0, entropy_sum=5, log_ratio_sum=-1),
    ]
    assert summarize(rows) == dict(length=2, accuracy=0.5, reward=50, entropy=2, log_ratio=0.25)
