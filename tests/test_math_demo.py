"""Offline checks for the three-stage math demonstration."""

import json
from pathlib import Path
import runpy
import sys
import pytest

RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "rl"


def test_split_integrity(monkeypatch, tmp_path):
    monkeypatch.chdir(RECIPE.parent / "fineweb-edu-and-more")
    monkeypatch.setattr(sys, "argv", ["demo_data", str(tmp_path)])
    runpy.run_path(str(RECIPE / "demo_data.py"), run_name="__main__")
    prompts = set()
    for name, n in [("train", 38400), ("test", 600), ("dev", 192), ("rl", 1800)]:
        rows = [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
        keys = {x["messages"][0]["content"] if name == "train" else x["prompt"] for x in rows}
        assert len(rows) == len(keys) == n
        assert prompts.isdisjoint(keys)
        prompts.update(keys)
    with pytest.raises(FileExistsError):
        runpy.run_path(str(RECIPE / "demo_data.py"), run_name="__main__")


def test_matched_pairs():
    paired = runpy.run_path(str(RECIPE / "demo_report.py"))["paired"]
    result = paired([False] * 6 + [True], [True] * 7)
    assert result["gains"] == 6 and result["losses"] == 0
    assert result["p"] == pytest.approx(0.03125)
    assert paired([True], [True])["p"] == 1


def test_report_rejects_missing_rows(tmp_path):
    report = runpy.run_path(str(RECIPE / "demo_report.py"))["report"]
    (tmp_path / "base-test.jsonl").write_text('{"i":0}\n')
    with pytest.raises(ValueError, match="Incomplete evaluation"):
        report(tmp_path)
