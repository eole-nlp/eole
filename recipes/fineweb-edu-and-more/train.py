"""Pack the pretraining mixture into a fixed number of next-token predictions."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer

from eole.config.run import TrainConfig
from eole.training.launcher import validate_training
from eole.training.worker import train_worker
from prep_tokenizer_vocab import REVISIONS, streams, build_vocab_tokens
from packed_validation import validation_sets

TARGETS = 7_000_000_000


def capture_rng():
    # Keep the sidecar JSON-only, including the NumPy Gaussian cache.
    algorithm, keys, index, cached, value = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=[algorithm, keys.tolist(), index, cached, value],
        torch=torch.get_rng_state().tolist(),
        cuda=torch.cuda.get_rng_state().tolist() if torch.cuda.is_initialized() else None,
    )


def restore_rng(state):
    version, keys, cached = state["python"]
    random.setstate((version, tuple(keys), cached))
    np.random.set_state(tuple(state["numpy"]))
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(torch.tensor(state["cuda"], dtype=torch.uint8))


class PackedStream:
    rng = None
    mixture = None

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
        self.mixture = [
            self.seed,
            [[name, spec["path_src"], spec["weight"]] for name, spec in config["data"].items() if name != "valid"],
        ]
        if resume:
            state = json.loads((resume.parent / f"{resume.name}.stream.json").read_text())
            if state.get("revisions", REVISIONS) != REVISIONS:
                raise ValueError("Restore the original dataset revisions")
            if state["tokenizer"] != self.signature:
                raise ValueError("Restore the original tokenizer before resuming")
            if state.get("mixture", self.mixture) != self.mixture:
                raise ValueError("Restore the original data sources, weights, order and seed")
            self.rng = state.get("rng")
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
            revisions=REVISIONS,
            mixture=self.mixture,
            rng=self.rng or capture_rng(),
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

    def batches(self, length, budget, batch_size, per_step, device="cuda"):
        if batch_size < length or batch_size % length or per_step % length:
            raise ValueError("Batch and update sizes must be multiples of the context length")
        # The worker reseeds and initializes model weights before requesting data.
        if self.rng is not None:
            restore_rng(self.rng)
            self.rng = None
        while self.position < budget:
            start = self.position
            remaining = min(budget - start, per_step - start % per_step)
            rows = max(1, min(batch_size, remaining) // length)
            width = min(length, remaining)
            ids = [self.window(width) for _ in range(rows)]
            if any(0 in row for row in ids):
                raise ValueError("Unexpected padding in packed stream")
            tokens = torch.tensor(ids, device=device, dtype=torch.long)
            yield dict(
                src=tokens[:, :-1].contiguous(),
                tgt=tokens[:, 1:].contiguous(),
                srclen=torch.full((rows,), width, device=device, dtype=torch.long),
                images=None,
                prefix_len=None,
                cid=["mix"] * rows,
                cid_line_number=[start + i * width for i in range(rows)],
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
    length = raw["transforms_configs"]["huggingface_tokenize"]["max_length"]
    per_step = 65536
    if training.accum_count != [math.ceil(per_step / training.batch_size)]:
        raise ValueError("Set accum_count to cover 65,536 targets per update")
    if math.ceil(TARGETS / per_step) != training.train_steps:
        raise ValueError("Set train_steps to match the packed target budget")
    validation = validation_sets(raw)
    stream = PackedStream(raw, args.resume)
    if args.resume and args.resume.name != f"step_{stream.position // per_step}":
        raise ValueError("Stream position does not match the checkpoint step")
    if stream.position % per_step:
        raise ValueError("Expected a complete optimizer step before resuming")

    def progress(event):
        if stream.position != min(event.step * per_step, TARGETS):
            raise RuntimeError("Stream and optimizer are out of sync. Resume from a completed checkpoint.")
        if event.step == 1 or event.step % config.report_every == 0 or stream.position == TARGETS:
            print(
                f"Step {event.step} completed {stream.position:,} / {TARGETS:,} targets",
                flush=True,
            )
        if event.step % training.save_checkpoint_steps == 0 or stream.position == TARGETS:
            root.mkdir(parents=True, exist_ok=True)
            stream.save(root / f"step_{event.step}.stream.json")

    try:
        result = train_worker(
            config,
            device_id=0,
            on_progress=progress,
            train_iter=stream.batches(length, TARGETS, training.batch_size, per_step),
            valid_iter=validation,
        )
    finally:
        for rows, _, _ in stream.rows:
            rows.close()
    if result.step != training.train_steps or stream.position != TARGETS or result.checkpoint is None:
        raise RuntimeError("Training ended before the final checkpoint")


if __name__ == "__main__":
    main()
