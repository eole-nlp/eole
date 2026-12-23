"""Prepare reusable held-out windows or evaluate an existing hybrid checkpoint."""

import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer

from prep_tokenizer_vocab import REVISIONS, source, streams

CACHE = Path("packed-validation.npz")
GROUPS = 64


def articles(lines):
    """WikiText level-one headings start articles. Keep paragraph newlines and subsections."""
    current = []
    for line in lines:
        text = line.strip()
        if not text:
            continue
        if current and text.startswith("= ") and text.endswith(" =") and not text.startswith("= ="):
            yield "".join(current)
            current = []
        current.append(line if line.endswith("\n") else line + "\n")
    if current:
        yield "".join(current)


def build(config, tokenizer):
    eos = tokenizer.token_to_id(config["eos_token"])
    tokenizer.no_truncation()
    tokenizer.no_padding()
    tokenizer.encode_special_tokens = True

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids + [eos]

    def flatten(docs):
        return np.fromiter(itertools.chain.from_iterable(docs), dtype=np.int32)

    samples = {}
    names = [name for name in config["data"] if name != "valid"]
    for name, (dataset, field, weight) in zip(names, streams(config, held_out=True), strict=True):
        print(f"Preparing {name}", flush=True)
        rows = iter(dataset)
        try:
            docs = [encode(row[field]) for row in itertools.islice(rows, GROUPS * weight)]
        finally:
            rows.close()
        if len(docs) != GROUPS * weight:
            raise ValueError(f"Too few held-out documents for {name}")
        samples[name] = docs

    rng = random.Random(config["seed"])
    mix = []
    for group in range(GROUPS):
        block = []
        for name, docs in samples.items():
            n = config["data"][name]["weight"]
            block.extend(docs[group * n : (group + 1) * n])
        rng.shuffle(block)
        mix.extend(block)

    print("Preparing WikiText articles", flush=True)
    wiki, field = source(config["data"]["valid"]["path_src"])
    wiki_ids = flatten(encode(text) for text in articles(row[field] for row in wiki))
    return {"mix": flatten(mix), **{name: flatten(docs) for name, docs in samples.items()}, "wikitext": wiki_ids}


def validation_data(config, cache=CACHE):
    fingerprint = dict(
        version=1,
        groups=GROUPS,
        sources=list(config["data"].items()),
        revisions=REVISIONS,
        seed=config["seed"],
        eos=config["eos_token"],
        tokenizer=hashlib.sha256(Path("tokenizer.json").read_bytes()).hexdigest(),
    )
    key = hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved["key"].item() != key:
                raise ValueError(f"Validation inputs changed. Move {cache} aside and prepare again.")
            names = ["mix", *(name for name in config["data"] if name != "valid"), "wikitext"]
            data = {name: saved[name] for name in names}
    else:
        data = build(config, Tokenizer.from_file("tokenizer.json"))
        with NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
            np.savez(tmp, key=key, **data)
        Path(tmp.name).replace(cache)
    for name, ids in data.items():
        if len(ids) < 2 or ids.min() <= 0 or ids.max() >= config["src_vocab_size"]:
            raise ValueError(f"Invalid or padded validation tokens for {name}")
        print(f"{name}: {len(ids) - 1:,} targets")
    return data


class Windows:
    """A fresh pass every validation, retaining the final partial window."""

    def __init__(self, name, ids, length, device="cuda"):
        self.name = name
        self.ids = ids
        self.length = length
        self.device = device

    def __iter__(self):
        for start in range(0, len(self.ids) - 1, self.length):
            ids = torch.as_tensor(self.ids[start : start + self.length + 1], dtype=torch.long, device=self.device)
            yield dict(
                src=ids[:-1].unsqueeze(0),
                tgt=ids[1:].unsqueeze(0),
                srclen=torch.tensor([len(ids) - 1], device=self.device),
                images=None,
                prefix_len=None,
                cid=[self.name],
                cid_line_number=[start],
            ), 0


def validation_sets(config):
    length = config["transforms_configs"]["huggingface_tokenize"]["max_length"]
    return {name: Windows(name, ids, length) for name, ids in validation_data(config).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Score this pretraining checkpoint after preparing the cache")
    args = parser.parse_args()
    raw = yaml.safe_load(Path("pretrain.yaml").read_text())
    sets = validation_sets(raw)
    if args.checkpoint is None:
        return

    with TemporaryDirectory() as output:
        raw["training"]["model_path"] = output
        evaluate(raw, args.checkpoint, sets)


def evaluate(raw, checkpoint, sets):
    from eole.config.run import TrainConfig
    from eole.training.worker import configure_process, prepare_trainer
    from eole.utils.logging import init_logger

    raw["training"].update(train_from=str(checkpoint.resolve()), reset_optim="all")
    raw["tensorboard"] = False
    config = TrainConfig(**raw)
    init_logger()
    configure_process(config, 0)
    context, trainer = prepare_trainer(config, 0)
    try:
        if context.vocabs["src"].tokens_to_ids != Tokenizer.from_file("tokenizer.json").get_vocab():
            raise ValueError("Checkpoint vocabulary differs from tokenizer")
        trainer.validate(sets)
    finally:
        trainer.report_manager.close()


if __name__ == "__main__":
    main()
