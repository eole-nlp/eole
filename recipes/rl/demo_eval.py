"""Greedy evaluation of fixed synthetic splits and GSM8K with exact numeric scoring."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from tokenizers import Tokenizer
from evaluate import load
from eole.scorers.math_answer import answer


def gsm():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    file = hf_hub_download(
        "openai/gsm8k",
        "main/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="740312add88f781978c0658806c59bc2815b9866",
    )
    for row in pq.read_table(file).to_pylist():
        value = answer(row["answer"])
        assert value is not None
        yield dict(task="gsm8k", prompt=row["question"] + " End with #### and the number.", gold=str(value))


@torch.no_grad()
def decode(model, ids, limit):
    decoder = model.decoder
    tokens = []
    done = torch.zeros(len(ids), device=ids.device, dtype=torch.bool)
    width = ids.size(1)
    try:
        decoder._init_cache(model.tgt_emb(ids), ids.eq(0).unsqueeze(1))
        for i in range(limit):
            if i == 1:
                decoder._extend_cache(threshold=limit, addzeros=limit)
            h, _, _ = model(ids, None, ids.new_full((len(ids),), ids.size(1)), step=0 if not i else width + i - 1)
            logits = model.generator(h[:, -1])
            logits[:, 0] = -torch.inf
            ids = logits.argmax(-1, keepdim=True)
            tokens.append(ids)
            done |= ids[:, 0].eq(2)
            if done.all():
                break
    finally:
        decoder._disable_cache()
    return torch.cat(tokens, 1).tolist()


def main():
    directory, checkpoint, name, split = sys.argv[1:]
    root = Path(directory)
    torch.manual_seed(42)
    tok = Tokenizer.from_file("tokenizer.json")
    tok.no_truncation()
    tok.no_padding()
    tok.encode_special_tokens = True
    model = load(Path(checkpoint), tok)
    rows = (
        list(gsm())
        if split == "gsm"
        else [json.loads(line) for line in (root / (split + ".jsonl")).read_text().splitlines()]
    )
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        ids = (
            tok.encode("user: " + row["prompt"] + "\n", add_special_tokens=False).ids
            + tok.encode("assistant:", add_special_tokens=False).ids
        )
        groups[len(ids)].append((i, ids))
    print(split, len(rows), len(groups), max(groups), flush=True)
    with (root / f"{name}-{split}.jsonl").open("w") as out:
        for index, group in enumerate(groups.values()):
            for start in range(0, len(group), 48):
                idx, ids = zip(*group[start : start + 48])
                generations = decode(model, torch.tensor(ids, device="cuda"), 96 if split == "gsm" else 48)
                for i, tokens in zip(idx, generations):
                    if 2 in tokens:
                        tokens = tokens[: tokens.index(2)]
                    pred = tok.decode(tokens, skip_special_tokens=True).strip()
                    value = answer(pred)
                    row = rows[i]
                    row.update(
                        i=i,
                        prediction=pred,
                        correct=value == answer(str(row["gold"])),
                        formatted=value is not None and "####" in pred,
                    )
                    print(json.dumps({k: v for k, v in row.items() if k not in ("prompt", "work")}), file=out)
            out.flush()
            if index % 20 == 0:
                print(index, flush=True)
    for task in sorted(set(r["task"] for r in rows)):
        subset = [r for r in rows if r["task"] == task]
        print(task, len(subset), mean(r["correct"] for r in subset), mean(r["formatted"] for r in subset))


if __name__ == "__main__":
    main()
