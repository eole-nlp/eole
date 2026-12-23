"""Generate disjoint synthetic splits and configure the hybrid math demonstration."""

import json
import random
import sys
from pathlib import Path

import yaml

rng = random.Random(743)
seen = set()
tasks = ["addition", "subtraction", "product", "division", "two_step", "word"]


def problem(task):
    for _ in range(10000):
        a, b = rng.randint(10, 249), rng.randint(2, 99)
        c = rng.randint(1, 49)
        plus = task == "addition" or (task == "word" and rng.randrange(2))
        if task == "product":
            key = ("*", *sorted((a, b)))
            expr = f"{a} * {b}"
            ans = a * b
        elif task == "division":
            key = ("/", a * b, b)
            expr = f"{a * b} / {b}"
            ans = a
        elif task == "two_step":
            key = ("two", *sorted((a, b)), c)
            expr = f"{a} + {b} - {c}"
            ans = a + b - c
        else:
            a, b = max(a, b), min(a, b)
            op = "+" if plus else "-"
            key = (op, a, b)
            expr = f"{a} {op} {b}"
            ans = a + b if plus else a - b
        if key not in seen:
            seen.add(key)
            break
    else:
        raise RuntimeError("Exhausted task pool")
    question = f"Calculate {expr}."
    if task == "word":
        action = "gets" if plus else "loses"
        question = f"Ana has {a} coins and {action} {b} coins. How many coins does she have now?"
    work = f"{expr} = {ans}"
    if task == "two_step":
        work = f"{a} + {b} = {a + b}\n{a + b} - {c} = {ans}"
    return dict(task=task, prompt=question + " End with #### and the number.", gold=ans, work=work)


def write(name, rows, chat=False):
    with (root / name).open("w") as f:
        for x in rows:
            if chat:
                x = dict(
                    messages=[
                        dict(role="user", content=x["prompt"]),
                        dict(role="assistant", content=f'{x["work"]}\n#### {x["gold"]}'),
                    ]
                )
            print(json.dumps(x), file=f)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty directory for a new run")
    for name, n in [("test", 100), ("dev", 32), ("rl", 300)]:
        rows = [problem(t) for t in tasks for _ in range(n)]
        write(name + ".jsonl", rows)
        if name == "dev":
            write("valid.jsonl", rows, True)
        if name == "rl":
            rng.shuffle(rows)
            write("group.jsonl", rows, True)
    rows = []
    for stage in [tasks[:2], tasks[:4], tasks, tasks, tasks, tasks]:
        block = [problem(stage[i % len(stage)]) for i in range(6400)]
        rng.shuffle(block)
        rows.extend(block)
    write("train.jsonl", rows, True)
    for mode in ("sft", "grpo"):
        sft = mode == "sft"
        cfg = yaml.safe_load(Path("sft.yaml" if sft else "../rl/grpo.yaml").read_text())
        cfg["transforms_configs"]["sft_tokenize"].update(
            max_length=512, max_completion_length=128, loss_on="completion"
        )
        cfg["data"]["train"]["path_src"] = str(root / ("train.jsonl" if sft else "group.jsonl"))
        cfg["data"]["valid"]["path_src"] = str(root / "valid.jsonl")
        cfg["report_every"] = 20
        cfg["training"].update(
            model_path=str(root / mode),
            learning_rate=2e-5 if sft else 1e-6,
            batch_size=32 if sft else 1,
            bucket_size=320 if sft else 8,
            bucket_size_init=320 if sft else 8,
            valid_batch_size=16,
            train_steps=1200 if sft else 500,
            save_checkpoint_steps=300 if sft else 100,
            valid_steps=300 if sft else 100,
            keep_checkpoint=4 if sft else 5,
            accum_count=[1],
        )
        if not sft:
            cfg["training"].update(
                rl_num_rollouts=8,
                rl_rollout_batch_size=8,
                rl_score_batch_size=8,
                rl_reference_device=1,
                rl_updates_per_group=2,
                rl_gen_max_length=48,
            )
        (root / (mode + ".yaml")).write_text(yaml.safe_dump(cfg, sort_keys=False))
