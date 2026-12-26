"""Ordered local JSONL with a cursor committed by the training loop."""

import hashlib
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def input_identity(config):
    files = {name: digest(spec.path_src) for name, spec in config.data.items()}
    files["tokenizer"] = digest(config.transforms_configs.sft_tokenize.path)
    if config.training.rl_reference_model:
        root = Path(config.training.rl_reference_model)
        files["reference"] = {
            p.name: digest(p) for p in (root / "config.json", root / "vocab.json", *root.glob("*.safetensors"))
        }
    return files


class OrderedJSONL:
    """A yielded cursor belongs to that batch, even when the reader moves ahead."""

    def __init__(self, path, size, repeat):
        self.path = Path(path)
        self.size = size
        self.repeat = repeat
        self.identity = None
        self.cursor = dict(epoch=0, offset=0, line=0)

    def commit(self, batch):
        self.cursor = batch["_cursor"]

    def state_dict(self):
        return dict(cursor=self.cursor, identity=self.identity)

    def load_state_dict(self, state):
        if self.identity != state["identity"]:
            raise ValueError("Exact resume requires unchanged data, tokenizer and reference files")
        cursor = state["cursor"]
        if not 0 <= cursor["offset"] <= self.path.stat().st_size or min(cursor["line"], cursor["epoch"]) < 0:
            raise ValueError("Invalid JSONL cursor")
        self.cursor = cursor

    def __iter__(self):
        epoch, offset, number = (self.cursor[key] for key in ("epoch", "offset", "line"))
        while self.repeat or epoch == 0:
            batch = []
            seen = offset > 0
            with self.path.open("rb") as file:
                file.seek(offset)
                for line in file:
                    number += 1
                    if not line.strip():
                        continue
                    seen = True
                    try:
                        batch.append(self.record(line, number))
                    except (ValueError, TypeError, KeyError) as exc:
                        raise ValueError(f"{self.path}:{number}: {exc}") from exc
                    if len(batch) == self.size:
                        yield dict(self.collate(batch), _cursor=dict(epoch=epoch, offset=file.tell(), line=number)), 0
                        batch = []
            if not seen:
                raise ValueError(f"Empty {self.kind} file: {self.path}")
            epoch += 1
            offset = number = 0
            if batch:
                yield dict(self.collate(batch), _cursor=dict(epoch=epoch, offset=0, line=0)), 0
