"""One device per process. Verifier-only online continuations."""

from pathlib import Path
import json
import random
import sys
import subprocess
import yaml
from check import read
from data import write, prompt

HERE = Path(__file__).resolve().parent


def train(d, warm, arm, seed, steps=1000, *, rate=5e-7, beta=0.0, interval=None, tag=""):
    name = f"{arm}-{seed}{tag}"
    if (d / f"{name}.done").exists():
        return
    rows = read(d / "train.jsonl")
    random.Random(seed).shuffle(rows)
    # The assistant slot carries only the puzzle metadata consumed by the scorer.
    write(
        d / f"{name}.jsonl",
        ({"messages": [prompt(row), {"role": "assistant", "content": json.dumps(row)}]} for row in rows),
    )
    cfg = yaml.safe_load((d / "warm.yaml").read_text())
    cfg["data"]["train"]["path_src"] = str(d / f"{name}.jsonl")
    cfg.update(seed=seed, report_every=10)
    cfg["training"].update(
        train_from=str(d / warm),
        model_path=str(d / name),
        batch_size=4,
        bucket_size=64,
        bucket_size_init=64,
        train_steps=steps,
        save_checkpoint_steps=interval or steps,
        keep_checkpoint=-1,
        valid_steps=steps + 1,
        reset_optim="all",
        learning_rate=rate,
        rl_algorithm="grpo",
        rl_group_objective=arm,
        rl_num_rollouts=16,
        rl_rollout_batch_size=64,
        rl_score_batch_size=8,
        rl_gen_max_length=24,
        rl_kl_coef=beta,
        rl_reference_model=str(d / warm) if beta else None,
        rl_reward_metric="COUNTDOWN",
    )
    config = d / f"{name}.yaml"
    config.write_text(yaml.safe_dump(cfg))
    with (d / f"{name}.log").open("w") as log:
        subprocess.run(["eole", "train", "-c", str(config)], stdout=log, stderr=subprocess.STDOUT, check=True)
    model = d / name / f"step_{steps}"
    if not (model / "model.00.safetensors").exists():
        raise RuntimeError(name)
    for state in model.parent.glob("step_*/optimizer.pt"):
        state.unlink()
    if (model.parent / "optimizer.pt").is_symlink():
        (model.parent / "optimizer.pt").unlink()
    (d / f"{name}.done").touch()


if __name__ == "__main__":
    d = Path(sys.argv[1]).resolve()
    for arg in sys.argv[3:]:
        arm, seed = arg.split("-")
        train(d, sys.argv[2], arm, int(seed))
