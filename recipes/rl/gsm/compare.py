"""GRPO against online filtered SFT on GSM8K, with verifier-only feedback.

Usage: python compare.py CONVERTED_QWEN OUTPUT_DIR (resumes finished steps).
"""

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

if __package__:
    from .score import correct, predictions
else:
    from score import correct, predictions

HERE = Path(__file__).resolve().parent
ARMS = ("grpo", "filtered", "gold")
RATES = (1e-6, 2e-6, 5e-6, 1e-5)
TUNE_SEED, SEEDS = 7, (11, 22, 33)
STEPS, BATCH, ROLLOUTS, DEV = 400, 4, 8, 256
SVAMP_SHA = "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"


def read(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def run(cmd, log):
    with log.open("w") as out:
        subprocess.run(cmd, check=True, stdout=out, stderr=subprocess.STDOUT, cwd=HERE)


def setup(src, d):
    """Build data and the shared warm start once."""
    if not (d / "ready").exists():
        d.mkdir(parents=True)  # Refuse to reuse a half-built directory.
        url = "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json"
        subprocess.run(["curl", "-fsSL", url, "-o", str(d / "svamp.json")], check=True)
        assert hashlib.sha256((d / "svamp.json").read_bytes()).hexdigest() == SVAMP_SHA
        run(["python", "prepare.py", str(src), str(d)], d / "prepare.log")

        pool = read(d / "pool.jsonl")
        assert len(pool) >= DEV + STEPS * BATCH
        write(d / "dev-full.jsonl", pool[:DEV])
        for split, name in [("dev", "dev-full"), ("gsm", "gsm"), ("svamp", "svamp")]:
            rows = read(d / f"{name}.jsonl")
            write(d / f"gold-{split}.jsonl", rows)
            # Zero-shot, exactly the format used in training.
            write(d / f"src-{split}.jsonl", [dict(messages=r["messages"][:1]) for r in rows])
        run(["eole", "train", "-c", str(d / "warm.yaml")], d / "warm.log")
        (d / "ready").touch()


def predict(d, model, name, split):
    out = d / f"{name}-{split}.txt"
    if not out.with_suffix(".done").exists():
        cmd = ["eole", "predict", "--model_path", str(model), "--src", str(d / f"src-{split}.jsonl")]
        cmd += ["--output", str(out), "--beam_size", "1", "--max_length", "160"]
        cmd += ["--top_k", "-1", "--seed", "741"] if split == "sample" else ["--top_k", "0"]
        run(cmd + ["--batch_size", "64", "--gpu_ranks", "0"], out.with_suffix(".log"))

    rows = read(d / f"gold-{split}.jsonl")
    hits = [correct(r, p) for r, p in zip(rows, predictions(out), strict=True)]
    out.with_suffix(".done").touch()
    return hits


def train(d, arm, rate, seed):
    name = f"{arm}-lr{rate:g}-s{seed}"
    model = d / name / f"step_{STEPS}"
    if not (d / f"{name}.done").exists():
        # Both arms see the same prompts in the same order for a given seed.
        rows = read(d / "pool.jsonl")[DEV : DEV + STEPS * BATCH]
        random.Random(seed).shuffle(rows)
        write(d / f"{name}-train.jsonl", rows)
        cfg = yaml.safe_load((d / "warm.yaml").read_text())
        cfg["data"]["train"]["path_src"] = str(d / f"{name}-train.jsonl")
        cfg.update(seed=seed, report_every=10)
        cfg["training"].update(
            train_from=str(d / "warm/step_375"),
            model_path=str(d / name),
            reset_optim="all",
            batch_size=BATCH,
            bucket_size=64,
            bucket_size_init=64,
            train_steps=STEPS,
            save_checkpoint_steps=STEPS,
            valid_steps=STEPS + 1,
            learning_rate=rate,
        )
        if arm != "gold":
            cfg["training"].update(
                rl_algorithm="grpo",
                rl_group_objective=arm,
                rl_num_rollouts=ROLLOUTS,
                rl_rollout_batch_size=BATCH * ROLLOUTS,
                rl_score_batch_size=4,
                rl_gen_max_length=160,
                rl_kl_coef=0.0,
                rl_reward_metric="MATH",
            )
        (d / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
        run(["eole", "train", "-c", str(d / f"{name}.yaml")], d / f"{name}.log")
        if not (model / "model.00.safetensors").is_file():
            raise RuntimeError(f"Missing checkpoint: {model}")
        (model / "optimizer.pt").unlink(missing_ok=True)
        if (model.parent / "optimizer.pt").is_symlink():
            (model.parent / "optimizer.pt").unlink()
        (d / f"{name}.done").touch()
    return name, model


def paired(a, b, draws=10000):
    """Report differences in percentage points, paired by seed and question."""
    delta = np.asarray(a, float) - np.asarray(b, float)
    diff = delta.mean(0)
    rng = np.random.default_rng(42)
    boot = [rng.choice(diff, len(diff)).mean() for _ in range(draws)]
    # Resample both axes, keeping the same questions across paired seeds.
    seeds, questions = delta.shape
    crossed = []
    for _ in range(draws):
        rows = rng.integers(seeds, size=seeds)
        cols = rng.integers(questions, size=questions)
        crossed.append(delta[rows].mean(0)[cols].mean())
    return dict(
        mean_pp=100 * diff.mean(),
        per_seed_pp=(100 * delta.mean(1)).tolist(),
        question_ci95_pp=(100 * np.percentile(boot, [2.5, 97.5])).tolist(),
        crossed_ci95_pp=(100 * np.percentile(crossed, [2.5, 97.5])).tolist(),
    )


def tune(d, arm):
    scores = {}
    for rate in RATES:
        name, model = train(d, arm, rate, TUNE_SEED)
        scores[rate] = float(np.mean(predict(d, model, name, "dev")))
    return scores, max(RATES, key=scores.get)


def sample_panel(d):
    # Secondary metric only. Select the same test questions for all methods.
    rows = random.Random(741).sample(read(d / "gold-gsm.jsonl"), 128)
    repeated = [r for r in rows for _ in range(8)]
    write(d / "gold-sample.jsonl", repeated)
    write(d / "src-sample.jsonl", [dict(messages=r["messages"][:1]) for r in repeated])


def evaluate(d, name, model):
    hits = {split: predict(d, model, name, split) for split in ("gsm", "svamp")}
    draws = np.array(predict(d, model, name, "sample")).reshape(-1, 8)
    hits["pass1"] = draws.mean(1).tolist()
    hits["pass8"] = draws.any(1).tolist()
    return hits


def summarize(arms, warm):
    results = {}
    for metric, baseline in warm.items():
        scores = {arm: [run[metric] for run in runs] for arm, runs in arms.items()}
        scores["warm"] = [baseline] * len(SEEDS)
        results[metric] = dict(
            n=len(baseline),
            means={arm: 100 * float(np.mean(h)) for arm, h in scores.items()},
            per_seed={arm: [100 * float(np.mean(h)) for h in hs] for arm, hs in scores.items()},
            differences={arm: paired(scores["grpo"], scores[arm]) for arm in ("filtered", "gold", "warm")},
        )
    return results


def supported(diff):
    return min(diff["per_seed_pp"]) > 0 and diff["question_ci95_pp"][0] > 0 and diff["crossed_ci95_pp"][0] > 0


def main(src, d):
    setup(src, d)
    dev, rates = {}, {}
    for arm in ARMS:
        dev[arm], rates[arm] = tune(d, arm)
    sample_panel(d)
    final = {arm: [train(d, arm, rates[arm], seed) for seed in SEEDS] for arm in ARMS}
    warm = evaluate(d, "warm", d / "warm/step_375")
    arms = {arm: [evaluate(d, *run) for run in runs] for arm, runs in final.items()}
    results = dict(steps=STEPS, batch=BATCH, rollouts=ROLLOUTS, seeds=SEEDS, dev=dev, learning_rates=rates)
    results.update(summarize(arms, warm))
    diffs = results["gsm"]["differences"]
    results["beats_online_filtered"] = supported(diffs["filtered"]) and supported(diffs["warm"])
    results["beats_both_controls"] = results["beats_online_filtered"] and supported(diffs["gold"])
    (d / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:3]))
