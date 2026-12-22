"""Pack the pretraining mixture into a fixed number of next-token predictions."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

from eole.config.run import TrainConfig
from eole.training.launcher import validate_training
from eole.training.worker import train_worker
from prep_tokenizer_vocab import streams, build_vocab_tokens

TARGETS = 7_000_000_000


class PackedStream:
    def __init__(self, config, resume=None):
        self.sources = list(streams(config))
        self.tokenizer = Tokenizer.from_file("tokenizer.json")
        tokens = build_vocab_tokens(self.tokenizer.get_vocab(), config["src_vocab_size"])
        if tokens != Path("vocab.txt").read_text(encoding="utf-8").splitlines() or tokens[0] != config["pad_token"]:
            raise ValueError("Re-export vocab.txt with prep_tokenizer_vocab.py")
        # Literal special-token strings in web text must not introduce padding.
        self.tokenizer.encode_special_tokens = True
        self.eos = self.tokenizer.token_to_id(config["eos_token"])
        self.signature = hashlib.sha256(Path("tokenizer.json").read_bytes()).hexdigest()
        self.pending = []
        self.position = 0
        self.restored_cursors = None
        self.seed = config["seed"]
        if resume:
            state = json.loads((resume.parent / f"{resume.name}.stream.json").read_text())
            if state["tokenizer"] != self.signature:
                raise ValueError("Restore the original tokenizer before resuming")
            for (dataset, _, _), cursor in zip(self.sources, state["sources"], strict=True):
                dataset.load_state_dict(cursor)
            # HF applies load_state_dict lazily on the first read.
            self.restored_cursors = state["sources"]
            self.pending = state["pending"]
            self.position = state["position"]
        self.rows = [(iter(dataset), field, weight) for dataset, field, weight in self.sources]

    def save(self, path):
        state = dict(
            tokenizer=self.signature,
            pending=self.pending,
            position=self.position,
            sources=self.restored_cursors or [dataset.state_dict() for dataset, _, _ in self.sources],
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(path)

    def window(self, length):
        while len(self.pending) <= length:
            documents = [next(rows)[field] for rows, field, weight in self.rows for _ in range(weight)]
            self.restored_cursors = None
            random.Random(self.seed + self.position + len(self.pending)).shuffle(documents)
            for encoding in self.tokenizer.encode_batch(documents, add_special_tokens=False):
                self.pending.extend(encoding.ids)
                self.pending.append(self.eos)
        # Reuse the last target as the next input, without scoring it twice.
        ids = self.pending[: length + 1]
        del self.pending[:length]
        self.position += length
        return ids

    def batches(self, length, budget):
        while self.position < budget:
            start = self.position
            ids = self.window(min(length, budget - start))
            if 0 in ids:
                raise ValueError("Unexpected padding in packed stream")
            tokens = torch.tensor([ids], device="cuda", dtype=torch.long)
            yield dict(
                src=tokens[:, :-1],
                tgt=tokens[:, 1:],
                srclen=torch.tensor([len(ids) - 1], device="cuda"),
                images=None,
                prefix_len=None,
                cid=["mix"],
                cid_line_number=[start],
            ), 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    raw = yaml.safe_load(Path("pretrain.yaml").read_text())
    config = TrainConfig(**raw)
    training = config.training
    root = Path(training.model_path)
    if args.resume:
        training.train_from = str(args.resume.resolve())
    elif root.exists():
        raise FileExistsError(f"Use --resume or choose a fresh model directory: {root}")
    validate_training(config)
    per_step = training.batch_size * training.accum_count[0]
    if math.ceil(TARGETS / per_step) != training.train_steps:
        raise ValueError("Set train_steps to match the packed target budget")
    stream = PackedStream(raw, args.resume)

    def progress(event):
        if stream.position != min(event.step * per_step, TARGETS):
            raise RuntimeError("Stream and optimizer are out of sync. Resume from a completed checkpoint.")
        if event.step == 1 or event.step % config.report_every == 0 or stream.position == TARGETS:
            print(f"Step {event.step} completed {stream.position:,} / {TARGETS:,} targets", flush=True)
        if event.step % training.save_checkpoint_steps == 0 or stream.position == TARGETS:
            root.mkdir(parents=True, exist_ok=True)
            stream.save(root / f"step_{event.step}.stream.json")

    try:
        result = train_worker(
            config, device_id=0, on_progress=progress, train_iter=stream.batches(training.batch_size, TARGETS)
        )
    finally:
        for rows, _, _ in stream.rows:
            rows.close()
    if result.step != training.train_steps or stream.position != TARGETS or result.checkpoint is None:
        raise RuntimeError("Training ended before the final checkpoint")


if __name__ == "__main__":
    main()
