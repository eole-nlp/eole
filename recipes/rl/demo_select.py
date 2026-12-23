"""Focus rollouts on task types with at least two greedy successes in development."""

import json
from collections import Counter
from pathlib import Path
import sys
import yaml


def select(root):
    dev = [json.loads(line) for line in (root / "sft-dev.jsonl").read_text().splitlines()]
    if len(dev) != 192:
        raise ValueError("Missing development predictions")
    counts = Counter(r["task"] for r in dev if r["correct"])
    tasks = {r["prompt"]: r["task"] for r in map(json.loads, (root / "rl.jsonl").read_text().splitlines())}
    rows = (root / "group.jsonl").read_text().splitlines()
    keep = [line for line in rows if counts[tasks[json.loads(line)["messages"][0]["content"]]] >= 2]
    if len(keep) < 250:
        raise ValueError("Too few successful dev examples to select rollouts")
    path = root / "selected.jsonl"
    path.write_text("\n".join(keep) + "\n")
    config = yaml.safe_load((root / "grpo.yaml").read_text())
    config["data"]["train"]["path_src"] = str(path.resolve())
    (root / "selected.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(counts, len(keep))


if __name__ == "__main__":
    select(Path(sys.argv[1]))
