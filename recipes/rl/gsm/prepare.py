"""Prepare the converted Qwen3.5 text weights and compact GSM8K solutions."""

import json
import random
import re
import sys
import shutil
from pathlib import Path
import pyarrow.parquet as pq
from safetensors.torch import load_file, save_file
from huggingface_hub import hf_hub_download
import yaml

src, d = map(Path, sys.argv[1:])
src = src.resolve()
d = d.resolve()
base = d / "base"
base.mkdir(parents=True)
conf = json.loads((src / "config.json").read_text())
m = conf["model"]
for k in ("encoder", "adapter", "spatial_merge_size"):
    m.pop(k, None)
m.update(architecture="transformer_lm", left_pad=False)
m["decoder"]["num_mtp_heads"] = 0
v = json.loads((src / "vocab.json").read_text())
special = dict(
    pad_token="<|im_end|>", eos_token="<|endoftext|>", bos_token="<|im_start|>", unk_token="<|object_ref_start|>"
)
v["specials"].update(special)
conf.update(special)
conf["training"].update(compute_dtype="torch.bfloat16", dropout=[0.0], attention_dropout=[0.0])
for f, obj in [("config", conf), ("vocab", v)]:
    (base / (f + ".json")).write_text(json.dumps(obj))
for file in ["tokenizer.json", "vocab.txt"]:
    shutil.copy(src / file, base / file)
weights = load_file(src / "model.00.safetensors")
save_file({k: w for k, w in weights.items() if k.startswith(("decoder.", "tgt_emb."))}, base / "model.00.safetensors")


def gsm(split):
    path = hf_hub_download(
        "openai/gsm8k",
        f"main/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision="740312add88f781978c0658806c59bc2815b9866",
    )
    for row in pq.read_table(path).to_pylist():
        eq = re.findall(r"<<([^<>]+)>>", row["answer"])
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        if split == "train" and not eq:
            continue
        yield row["question"], "; ".join(eq) + "\n#### " + gold


def chat(pair):
    q, a = pair
    return dict(
        messages=[
            dict(role="user", content="Solve using equations. End with #### and the answer.\n" + q),
            dict(role="assistant", content=a),
        ]
    )


rows = list(gsm("train"))
random.Random(740).shuffle(rows)
svamp = [
    (r["Body"] + " " + r["Question"], "#### " + str(r["Answer"])) for r in json.loads((d / "svamp.json").read_text())
]
for name, data in dict(
    warm=rows[:3000], dev=rows[3000:3032], extra=rows[3032:3096], pool=rows[3032:], gsm=list(gsm("test")), svamp=svamp
).items():
    (d / (name + ".jsonl")).write_text("".join(json.dumps(chat(x)) + "\n" for x in data))
cfg = yaml.safe_load(Path("../decoder.yaml").read_text())
cfg.update(special)
cfg.update(src_vocab=str(base / "vocab.txt"), src_vocab_size=248320, tgt_vocab_size=248320, report_every=20)
cfg["transforms_configs"]["sft_tokenize"].update(
    path=str(base / "tokenizer.json"), max_length=512, max_completion_length=160
)
cfg["data"]["train"]["path_src"] = str(d / "warm.jsonl")
cfg["data"]["valid"]["path_src"] = str(d / "dev.jsonl")
t = cfg["training"]
for k in list(t):
    if k.startswith("rl_"):
        del t[k]
t.update(
    train_from=str(base),
    model_path=str(d / "warm"),
    batch_size=8,
    bucket_size=128,
    bucket_size_init=128,
    train_steps=375,
    valid_steps=375,
    save_checkpoint_steps=375,
    accum_count=[1],
    dropout=[0.0],
    attention_dropout=[0.0],
    valid_batch_size=4,
)
(d / "warm.yaml").write_text(yaml.safe_dump(cfg))
