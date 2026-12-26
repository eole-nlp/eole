import random
import sys
import json
import yaml
from pathlib import Path

d = Path(sys.argv[1])
p = d / "base/config.json"
config = json.loads(p.read_text())
warm = yaml.safe_load((d / "warm.yaml").read_text())
for k in ["transforms", "transforms_configs"]:
    config[k] = warm[k]
config["inference"] = {}
p.write_text(json.dumps(config))


def read(name):
    return [json.loads(row)["messages"] for row in (d / f"{name}.jsonl").read_text().splitlines()]


prefix = sum(read("warm")[1:3], [])

panel = []
for name in ["gsm", "svamp"]:
    panel += random.Random(741).sample(read(name), 128)


def write(name, items):
    (d / f"{name}.jsonl").write_text("".join(json.dumps(dict(messages=row)) + "\n" for row in items))


write("panel", panel)
write("greedy", [prefix + r[:1] for r in panel])
write("sample", [prefix + r[:1] for r in panel[:32] for _ in range(8)])
write("candidates", [r[:1] for r in read("extra")[:64] for _ in range(4)])
