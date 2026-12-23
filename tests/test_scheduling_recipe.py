"""Audit the scheduling verifier independently from the generated training labels."""

import itertools
from pathlib import Path
import runpy

import pytest

RECIPE = Path(__file__).resolve().parents[1] / "recipes/rl/scheduling"


@pytest.mark.parametrize("single,crowded", [(True, False), (False, False), (False, True)])
def test_unique_and_valid_calendars(single, crowded):
    examples = runpy.run_path(str(RECIPE / "run.py"))["examples"]
    unions = set()
    for prompt, mask, label in itertools.islice(examples(single, crowded), 4864):
        a, b = [set(s.split(": ")[1].split()) for s in prompt.splitlines()[1:3]]
        union = frozenset(a | b)
        assert len(a) == len(b) == 6
        assert union not in unions
        unions.add(union)
        assert mask[label]
        for j, value in enumerate(mask):
            required = set("ABCDEFGHIJKLMNOP"[j : j + (1 if single else 2)])
            assert value == union.isdisjoint(required)
    assert len(unions) == (1105 if crowded else 4864)


def test_dev_selection(tmp_path):
    import json

    report = runpy.run_path(str(RECIPE / "report.py"))
    for lr, acc, mass in zip(report["RATES"], [0.8, 0.85, 0.85, 0.8, 0.7], [0.9, 0.7, 0.8, 0.9, 0.95], strict=True):
        (tmp_path / f"sft-7-lr{lr:g}-dev.json").write_text(json.dumps(dict(accuracy=acc, mass=mass)))
    assert report["select"](tmp_path, "sft") == 5e-6


def test_paired_calendars():
    import numpy as np

    paired = runpy.run_path(str(RECIPE / "report.py"))["paired"]
    result = paired(np.array([[1.0, -1.0], [-1.0, 1.0]]))
    assert result["calendar_ci95_pp"] == [0.0, 0.0]


def test_summary_uses_paired_calendar_outcomes(tmp_path):
    import json

    api = runpy.run_path(str(RECIPE / "report.py"))
    path = tmp_path / "double"
    path.mkdir()
    matched = tmp_path / "matched"
    matched.mkdir()
    for mode in api["MODES"]:
        for rate in api["RATES"]:
            (path / f"{mode}-7-lr{rate:g}-dev.json").write_text(json.dumps(dict(accuracy=0.5, mass=0.5)))
    for split in ("test", "crowded"):
        sample = dict(hit=[True, False], valid_mass=[0.9, 0.1], accuracy=0.5, mass=0.5)
        for name in ("warm-11", "base"):
            (path / f"{name}-{split}.json").write_text(json.dumps(sample))
        for seed in api["SEEDS"]:
            for mode in api["MODES"]:
                (path / f"{mode}-{seed}-{split}.json").write_text(json.dumps(sample))
            (matched / f"filtered-{seed}-{split}.json").write_text(
                json.dumps(dict(hit=[False, False], valid_mass=[0.1, 0.1]))
            )
    result = api["report"](path)
    assert result["test"]["grpo_minus_filtered_fixed"]["hit"]["mean_pp"] == 50
    assert result["crowded"]["grpo_minus_sft"]["hit"]["mean_pp"] == 0
