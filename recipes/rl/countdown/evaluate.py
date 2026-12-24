"""Generate greedy and eight-sample panels for both problem sizes."""

from pathlib import Path
import subprocess
import sys
import json
from data import prompt, write
from check import read, score


def panels(d):
    for split in ["three", "four"]:
        rows = read(d / f"{split}.jsonl")[:500]
        write(d / f"{split}8.jsonl", rows)
        write(d / f"{split}8-input.jsonl", ({"messages": [prompt(r)]} for r in rows for _ in range(8)))


def evaluate(d, model, name):
    for split in ("three", "four", "three8", "four8"):
        out = d / f"{name}-{split}.done"
        if out.exists():
            continue
        sampled = split.endswith("8")
        subprocess.run(
            ["bash", "predict.sh", str(d), model, name, split, "-1" if sampled else "0"],
            check=True,
            cwd=Path(__file__).parent,
        )
        summary, _ = score(d, name, split, 8 if sampled else 1)
        out.write_text(json.dumps(summary))
        print(name, split, summary, flush=True)


if __name__ == "__main__":
    d = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        panels(d)
    for name in sys.argv[2:]:
        evaluate(d, (d / "initial").read_text().strip() if name == "start" else name + "/step_1000", name)
