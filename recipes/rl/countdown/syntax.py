"""Warm up on notation alone. No target, no solutions of scored tasks."""

import sys
import random
from pathlib import Path
import yaml
from data import write, HEADER
from check import read

d = Path(sys.argv[1])
kind = sys.argv[2]
if kind not in ("syntax", "any"):
    raise ValueError(kind)
cfg = yaml.safe_load((d / "warm.yaml").read_text())
rng = random.Random(826)
rows = []
seen = {tuple(sorted(r["numbers"])) for s in ("probe", "train", "dev", "three") for r in read(d / f"{s}.jsonl")}
ops = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}
while len(rows) < 352:
    nums = rng.sample(range(1, 51), 3)
    key = tuple(sorted(nums))
    if key in seen:
        continue
    seen.add(key)
    a, b, c = nums
    x, y = rng.choices(list(ops), k=2)
    pattern = rng.choice(["({}{}{}){}{}", "{}{}({}{}{})", "{}{}{}{}{}"])
    expr = pattern.format(a, x, b, y, c)
    text = pattern.format(a, " " + ops[x] + " ", b, " " + ops[y] + " ", c)
    rng.shuffle(nums)
    user = HEADER + "Numbers: " + " ".join(map(str, nums)) + " Write in symbols: " + text + "\nExpression:"
    if kind == "any":
        user = HEADER + "Numbers: " + " ".join(map(str, nums)) + " Target: any\nExpression:"
    rows.append(dict(messages=[dict(role="user", content=user), dict(role="assistant", content=expr)]))
for split, subset in [("train", rows[:320]), ("valid", rows[320:])]:
    path = d / f"{kind}-{split}.jsonl"
    write(path, subset)
    cfg["data"][split]["path_src"] = str(path)
cfg["training"].update(model_path=str(d / kind), train_steps=40, valid_steps=40, save_checkpoint_steps=40)
(d / f"{kind}.yaml").write_text(yaml.safe_dump(cfg))
