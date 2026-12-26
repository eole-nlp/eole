"""Build a text-only decoder from the converted Qwen3.5-0.8B-Base weights."""

import json
import shutil
from safetensors.torch import load_file, save_file


def prepare_text(src, d):
    base = d / "base"
    base.mkdir(parents=True)
    conf = json.loads((src / "config.json").read_text())
    m = conf["model"]
    for k in ("encoder", "adapter", "spatial_merge_size"):
        m.pop(k, None)
    m.update(architecture="transformer_lm", left_pad=False)
    m["decoder"]["num_mtp_heads"] = 0
    v = json.loads((src / "vocab.json").read_text())
    # Base uses endoftext for both EOS and padding. Preserve the checkpoint
    # terminator and reserve the unused chat delimiter for completion masking.
    eos = v["specials"]["eos_token"]
    pad = v["specials"].get("pad_token")
    if not pad or pad == eos:
        pad = "<|im_end|>" if eos == "<|endoftext|>" else "<|endoftext|>"
    special = dict(pad_token=pad, eos_token=eos, bos_token="<|im_start|>", unk_token="<|object_ref_start|>")
    v["decoder_start_token"] = conf["decoder_start_token"] = ""
    v["specials"].update(special)
    conf.update(special)
    conf["training"].update(compute_dtype="torch.bfloat16", dropout=[0.0], attention_dropout=[0.0])
    for f, obj in [("config", conf), ("vocab", v)]:
        (base / (f + ".json")).write_text(json.dumps(obj))
    for file in ["tokenizer.json", "vocab.txt"]:
        shutil.copy(src / file, base / file)
    weights = load_file(src / "model.00.safetensors")
    save_file(
        {k: w for k, w in weights.items() if k.startswith(("decoder.", "tgt_emb."))}, base / "model.00.safetensors"
    )
    return base, special
