"""Summarize paired results and check that all evaluation rows were scored."""

import json
import math
from pathlib import Path
import sys

import numpy as np


def paired(a, b):
    gains = sum(y and not x for x, y in zip(a, b))
    losses = sum(x and not y for x, y in zip(a, b))
    n = gains + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n)
    counts = np.array([gains, losses, len(a) - n])
    draws = np.random.default_rng(42).multinomial(len(a), counts / len(a), size=20000)
    bounds = np.percentile((draws[:, 0] - draws[:, 1]) * 100 / len(a), [2.5, 97.5])
    return dict(gains=gains, losses=losses, delta_pp=100 * (gains - losses) / len(a), ci95_pp=bounds.tolist(), p=p)


def report(root):
    result = {}
    for split, size in [("test", 600), ("gsm", 1319)]:
        models = {}
        for name in ("base", "sft", "grpo"):
            data = [json.loads(line) for line in (root / f"{name}-{split}.jsonl").read_text().splitlines()]
            models[name] = sorted(data, key=lambda r: r["i"])
            if [r["i"] for r in models[name]] != list(range(size)):
                raise ValueError(f"Incomplete evaluation {name} {split}")
            if [(r["task"], r["gold"]) for r in models[name]] != [(r["task"], r["gold"]) for r in models["base"]]:
                raise ValueError("Mismatched test sets")
        tasks = sorted({r["task"] for r in models["base"]})
        if split == "test":
            synthetic = models
            tasks += ["arithmetic", "all"]
        for task in tasks:
            idx = [
                i
                for i, r in enumerate(models["base"])
                if task == "all" or task == r["task"] or (task == "arithmetic" and r["task"] != "word")
            ]
            correct = {m: [rows[i]["correct"] for i in idx] for m, rows in models.items()}
            result[task] = dict(
                n=len(idx),
                correct={m: sum(x) for m, x in correct.items()},
                formatted={m: sum(rows[i]["formatted"] for i in idx) for m, rows in models.items()},
                grpo_vs_sft=paired(correct["sft"], correct["grpo"]),
            )
    problems = [json.loads(line) for line in (root / "test.jsonl").read_text().splitlines()]
    result["setup_matches"] = {
        m: sum(
            row["prediction"].split(" = ")[0] == problem["work"].split(" = ")[0]
            for row, problem in zip(rows, problems, strict=True)
        )
        for m, rows in synthetic.items()
    }
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
