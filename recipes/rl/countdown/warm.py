"""Teach the response format using only two-operand problems."""

import json
import random
import sys
from pathlib import Path
import yaml
from data import prompt, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_text import prepare_text  # noqa: E402

d = Path(sys.argv[1]).resolve()
base, special = prepare_text(Path(sys.argv[2]).resolve(), d)
rng = random.Random(741)
items = []
seen = set()
while len(items) < 832:
    op = rng.choice("+-*/")
    a, b = sorted(rng.sample(range(1, 51), 2), reverse=True)
    if op == "/" and a % b:
        continue
    target = {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]
    if target > 500 or target in (a, b) or (a, b, target) in seen:
        continue
    seen.add((a, b, target))
    nums = [a, b]
    rng.shuffle(nums)
    items.append(
        dict(messages=[prompt(dict(numbers=nums, target=target)), dict(role="assistant", content=f"{a}{op}{b}")])
    )
write(d / "format.jsonl", items[:800])
write(d / "valid.jsonl", items[800:])
cfg = yaml.safe_load(Path("../decoder.yaml").read_text())
cfg.update(
    **special,
    src_vocab=str(d / "base/vocab.txt"),
    src_vocab_size=248320,
    tgt_vocab_size=248320,
    report_every=10,
)
cfg["transforms_configs"]["sft_tokenize"].update(
    path=str(d / "base/tokenizer.json"), max_length=256, max_completion_length=64
)
for s, name in [("train", "format"), ("valid", "valid")]:
    cfg["data"][s]["path_src"] = str(d / f"{name}.jsonl")
t = cfg["training"]
for k in list(t):
    if k.startswith("rl_"):
        del t[k]
t.update(
    train_from=str(d / "base"),
    model_path=str(d / "warm"),
    batch_size=8,
    bucket_size=128,
    bucket_size_init=128,
    train_steps=100,
    valid_steps=100,
    save_checkpoint_steps=100,
    accum_count=[1],
    dropout=[0.0],
    attention_dropout=[0.0],
    valid_batch_size=4,
)
(d / "warm.yaml").write_text(yaml.safe_dump(cfg))

p = base / "config.json"
conf = json.loads(p.read_text())
conf.update(transforms=cfg["transforms"], transforms_configs=cfg["transforms_configs"], inference={})
p.write_text(json.dumps(conf))
cfg["training"].update(model_path=str(d / "short"), train_steps=10, valid_steps=10, save_checkpoint_steps=10)
(d / "short.yaml").write_text(yaml.safe_dump(cfg))
