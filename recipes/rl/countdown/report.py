"""Average matched results by seed and question with paired bootstrap intervals."""

import sys
import json
from pathlib import Path
import numpy as np
from check import score, read
from data import additive

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gsm"))
from compare import paired  # noqa: E402

SEEDS = [11, 22, 33]


def results(d):
    summary = dict(seeds=SEEDS)
    for split in ("three", "four", "three8", "four8"):
        group = 8 if split.endswith("8") else 1
        data = {}
        for arm in ("start", "filtered", "grpo"):
            names = [f"{arm}-{seed}" for seed in SEEDS] if arm != "start" else ["start"]
            runs = [score(d, name, split, group) for name in names]
            data[arm] = dict(hits=np.stack([h for _, h in runs]), valid=[r["valid"] for r, _ in runs])
        summary[split] = dict(
            valid_percent={arm: (100 * np.array(v["valid"]) / v["hits"][0].size).tolist() for arm, v in data.items()}
        )
        # Exploratory split: do gains extend beyond sums and differences?
        if group == 1:
            mask = np.array([additive(r) for r in read(d / f"{split}.jsonl")])
            for label, subset in [("additive", mask), ("requires_product_or_division", ~mask)]:
                summary[split][label] = dict(
                    n=int(subset.sum()),
                    correct_per_seed={arm: v["hits"][:, subset, 0].sum(1).tolist() for arm, v in data.items()},
                )
        for metric in (["pass1", "pass8"] if group == 8 else ["greedy"]):
            hits = {arm: (v["hits"].any(2) if metric == "pass8" else v["hits"].mean(2)) for arm, v in data.items()}
            summary[split][metric] = dict(
                means={arm: 100 * float(h.mean()) for arm, h in hits.items()},
                per_seed={arm: (100 * h.mean(1)).tolist() for arm, h in hits.items()},
                grpo_minus_filtered=paired(hits["grpo"], hits["filtered"]),
                grpo_minus_start=paired(hits["grpo"], hits["start"]),
            )
    (d / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    results(Path(sys.argv[1]))
