"""Select by development success and report paired comparisons on held-out calendars."""

import json
from pathlib import Path
import sys
import numpy as np

MODES = ("sft", "all", "grpo", "filtered")
SEEDS = (11, 22, 33, 44, 55)
RATES = (1e-6, 2e-6, 5e-6, 2e-5, 5e-5)


def select(path, mode):
    def score(lr):
        r = json.loads((path / f"{mode}-7-lr{lr:g}-dev.json").read_text())
        return r["accuracy"], r["mass"]

    return max(RATES, key=score)


def paired(diff):
    # Pair by calendar, keeping each calendar's five training outcomes together.
    means = diff.mean(0)
    rng = np.random.default_rng(42)
    boot = np.array([rng.choice(means, (100, len(means))).mean(1) for _ in range(100)])
    return dict(
        mean_pp=100 * means.mean(),
        per_seed_pp=(100 * diff.mean(1)).tolist(),
        calendar_ci95_pp=np.percentile(100 * boot, [2.5, 97.5]).tolist(),
    )


def report(path):
    results = {"learning_rates": {m: select(path, m) for m in MODES}}
    results["dev"] = {}
    for m in MODES:
        results["dev"][m] = {}
        for lr in RATES:
            trial = json.loads((path / f"{m}-7-lr{lr:g}-dev.json").read_text())
            results["dev"][m][str(lr)] = [trial["accuracy"], trial["mass"]]
    for split in ("test", "crowded"):
        stats = {}
        for name in ("base", "warm-11"):
            r = json.loads((path / f"{name}-{split}.json").read_text())
            stats[name] = {k: r[k] for k in ("accuracy", "mass")}
        stats["n"] = len(r["hit"])
        data = {}
        modes = list(MODES)
        if (path.parent / "matched").is_dir():
            modes.append("filtered_fixed")
        for mode in modes:
            folder, stem = (path.parent / "matched", "filtered") if mode == "filtered_fixed" else (path, mode)
            rows = [json.loads((folder / f"{stem}-{s}-{split}.json").read_text()) for s in SEEDS]
            data[mode] = {k: np.array([r[k] for r in rows], dtype=float) for k in ("hit", "valid_mass")}
            for arr in data[mode].values():
                if arr.shape != (len(SEEDS), stats["n"]) or not ((arr >= 0) & (arr <= 1.000001)).all():
                    raise ValueError(f"Invalid scores for {mode} on {split}")
            stats[mode] = {k: dict(mean=v.mean(), seeds=v.mean(1).tolist()) for k, v in data[mode].items()}
        for mode in modes:
            if mode == "grpo":
                continue
            stats["grpo_minus_" + mode] = {k: paired(x - data[mode][k]) for k, x in data["grpo"].items()}
        results[split] = stats
    return results


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if len(sys.argv) > 2:
        print(select(path, sys.argv[2]))
    else:
        print(json.dumps(report(path), indent=2))
