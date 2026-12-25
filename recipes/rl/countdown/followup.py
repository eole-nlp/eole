"""Fresh three-operand Countdown experiment. See FINAL.md for the decision rule."""

import json
import random
import sys
import subprocess
from pathlib import Path
import numpy as np
from check import read, score
from data import additive, draw, prompt, write
from run import train
from report import paired

HERE = Path(__file__).resolve().parent
ARMS = ("grpo", "filtered")
RATES = (2.5e-7, 5e-7)
BETAS = (0.0, 0.04)
SEEDS = (101, 202, 303)


def prepare(original, d):
    d.mkdir()
    seen = {(3, 6, 8), (2, 4, 9)}
    for split in ("probe", "train", "dev", "three"):
        seen.update(tuple(sorted(r["numbers"])) for r in read(original / f"{split}.jsonl"))
    for split in ("train", "valid"):
        for r in read(original / f"any-{split}.jsonl"):
            numbers = r["messages"][0]["content"].rsplit("Numbers: ", 1)[1].split(" Target:")[0]
            seen.add(tuple(sorted(map(int, numbers.split()))))
    rng = random.Random(250684)

    def panel(name, rows, n=1):
        write(d / f"{name}.jsonl", rows)
        write(d / f"{name}-input.jsonl", ({"messages": [prompt(row)]} for row in rows for _ in range(n)))

    for split, count in [("train", 4000), ("dev", 512), ("three", 2000)]:
        bins = [[], []]
        while min(map(len, bins)) < count // 2:
            if len(seen) >= 19600:
                raise ValueError("Exhausted available triples")
            row = draw(rng, 3, seen)
            bucket = bins[int(additive(row))]
            if len(bucket) < count // 2:
                bucket.append(row)
        rows = bins[0] + bins[1]
        rng.shuffle(rows)
        panel(split, rows)
        if split == "dev":
            panel("trace", rows[:128], 8)
        if split == "three":
            panel("three8", rows[:500], 8)
    (d / "initial").symlink_to(original / "any/step_40", target_is_directory=True)
    (d / "warm.yaml").symlink_to(original / "warm.yaml")


def predict(d, model, name, split):
    marker = d / f"{name}-{split}.stats"
    if marker.exists():
        return json.loads(marker.read_text())
    n = 8 if split in ("trace", "three8") else 1
    subprocess.run(["bash", "predict.sh", str(d), model, name, split, "-1" if n == 8 else "0"], cwd=HERE, check=True)
    stats, hits = score(d, name, split, n)
    answers = (d / f"{name}-{split}.txt").read_bytes().decode().removesuffix("\n").split("\n")
    stats.update(samples=hits.size, operators={op: sum(op in s for s in answers) / len(answers) for op in "+-*/"})
    marker.write_text(json.dumps(stats))
    return stats


def tag(rate, beta):
    return f"-r{rate:g}-kl{beta:g}"


def tune(d, index):
    # Both methods at the same setting use the same physical GPU.
    for rate, beta in zip(RATES, BETAS[:: 1 if index == 0 else -1]):
        for arm in ARMS[:: 1 if index == 0 else -1]:
            suffix = tag(rate, beta)
            name = f"{arm}-71{suffix}"
            train(d, "initial", arm, 71, rate=rate, beta=beta, tag=suffix)
            result = predict(d, name + "/step_1000", name, "dev")
            print(name, result, flush=True)


def choose(grid):
    # Prefer smaller settings on ties regardless of grid enumeration order.
    rates = {b: {a: max(RATES, key=lambda r: (grid[a, r, b], -r)) for a in ARMS} for b in BETAS}
    beta = max(BETAS, key=lambda b: (sum(grid[a, rates[b][a], b] for a in ARMS), -b))
    return dict(beta=beta, rates=rates[beta])


def lock(d):
    grid = {
        (arm, r, b): json.loads((d / f"{arm}-71{tag(r, b)}-dev.stats").read_text())["correct"]
        for arm in ARMS
        for r in RATES
        for b in BETAS
    }
    selection = choose(grid)
    selection["dev_correct"] = {arm + tag(r, b): v for (arm, r, b), v in grid.items()}
    path = d / "selection.json"
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError("Selection already fixed")
    path.write_text(json.dumps(selection, indent=2) + "\n")
    print(selection, flush=True)


def final(d, index):
    config = json.loads((d / "selection.json").read_text())
    if index == 1:
        for split in ("three", "three8"):
            predict(d, "initial", "start", split)
    for seed in SEEDS[index::2]:
        for arm in ARMS if seed == 101 else reversed(ARMS):
            name = f"{arm}-{seed}"
            train(d, "initial", arm, seed, rate=config["rates"][arm], beta=config["beta"], interval=200)
            for step in range(200, 1001, 200):
                predict(d, f"{name}/step_{step}", f"{name}-{step}", "trace")
            for split in ("three", "three8"):
                stats = predict(d, name + "/step_1000", name, split)
                print(name, split, stats, flush=True)


def beats(diff):
    return min(diff["per_seed_pp"]) > 0 and min(diff[key][0] for key in ("question_ci95_pp", "crossed_ci95_pp")) > 0


def summarize(d):
    result = json.loads((d / "selection.json").read_text())
    result["seeds"] = SEEDS
    result["traces"] = {p.name.removesuffix("-trace.stats"): json.loads(p.read_text()) for p in d.glob("*-trace.stats")}
    for split, n in [("three", 1), ("three8", 8)]:
        answers = {"start": score(d, "start", split, n)[1][None]}
        for a in ARMS:
            answers[a] = np.stack([score(d, f"{a}-{seed}", split, n)[1] for seed in SEEDS])
        for metric in (["greedy"] if n == 1 else ["pass1", "pass8"]):
            hits = {a: (h.any(2) if metric == "pass8" else h.mean(2)) for a, h in answers.items()}
            stats = dict(
                means={a: 100 * float(h.mean()) for a, h in hits.items()},
                per_seed={a: (100 * h.mean(1)).tolist() for a, h in hits.items()},
            )
            for a, b in (("grpo", "filtered"), ("filtered", "grpo"), ("grpo", "start"), ("filtered", "start")):
                stats[f"{a}_minus_{b}"] = paired(hits[a], hits[b])
            if n == 1:
                mask = np.array([additive(r) for r in read(d / "three.jsonl")])
                for name, subset in [("signed_sum", mask), ("requires_product_or_division", ~mask)]:
                    stats[name] = {a: h[:, subset].sum(1).tolist() for a, h in hits.items()}
                result["winner"] = "inconclusive"
                for a, b in (("grpo", "filtered"), ("filtered", "grpo")):
                    if beats(stats[f"{a}_minus_{b}"]) and beats(stats[f"{a}_minus_start"]):
                        result["winner"] = a
            result[metric] = stats
    (d / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["winner"], result["greedy"]["means"])


if __name__ == "__main__":
    d = Path(sys.argv[1]).resolve()
    original = Path(sys.argv[2]).resolve()
    if not d.exists():
        prepare(original, d)
    predict(d, "initial", "start", "trace")
    for idx in (0, 1):
        tune(d, idx)
    lock(d)
    for idx in (0, 1):
        final(d, idx)
    summarize(d)
