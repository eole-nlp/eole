import json
import sys
from pathlib import Path
import numpy as np
from eole.scorers.countdown import expression


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score(d, name, split, group):
    tasks = read(d / f"{split}.jsonl")
    pred = (d / f"{name}-{split}.txt").read_bytes().decode().removesuffix("\n").split("\n")
    assert len(pred) == len(tasks) * group, (len(pred), len(tasks))
    values = [expression(p.replace("｟newline｠", "\n"), tasks[i // group]["numbers"]) for i, p in enumerate(pred)]
    hits = np.array([v == tasks[i // group]["target"] for i, v in enumerate(values)]).reshape(-1, group)
    return (
        dict(
            valid=sum(v is not None for v in values),
            correct=int(hits.sum()),
            mixed=int((hits.any(1) & ~hits.all(1)).sum()),
            solved=int(hits.any(1).sum()),
        ),
        hits,
    )


if __name__ == "__main__":
    print(score(Path(sys.argv[1]), sys.argv[2], "probe", 16)[0])
