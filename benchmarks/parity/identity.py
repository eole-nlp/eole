"""Identify the actual local checkpoint, independent of its directory name."""

import hashlib
from pathlib import Path


def checkpoint(path):
    root = Path(path)
    files = {}
    for file in sorted(root.iterdir()):
        if file.is_file() and file.suffix in {".json", ".jinja", ".model", ".safetensors", ".txt"}:
            with file.open("rb") as stream:
                files[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not any(root.glob("model.*.safetensors")) or not {"config.json", "vocab.json"} <= files.keys():
        raise ValueError(f"Expected a converted Eole model at {root}")
    return files
