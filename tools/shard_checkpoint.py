"""Repack a completed, flat Eole checkpoint for inference without modifying the source."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file


def shard_checkpoint(source, destination, max_bytes):
    """Split at tensor boundaries and publish the complete directory in one rename."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    if max_bytes <= 0:
        raise ValueError("Shard size must be positive")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if destination.resolve().is_relative_to(source):
        raise ValueError("Choose a destination outside the source directory")
    for required in ("config.json", "vocab.json"):
        if not (source / required).is_file():
            raise ValueError(f"Missing {required}")
    weights = sorted(source.glob("model.*.safetensors"))
    if not weights:
        raise ValueError("No Eole weight files found")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        for asset in source.iterdir():
            if asset in weights or asset.name in {".cache", "model.safetensors.index.json"}:
                continue
            if not asset.is_file():
                raise ValueError(f"Expected a flat checkpoint, found {asset.name}")
            shutil.copy2(asset, stage / asset.name)

        seen = set()
        tensors = {}
        size = count = 0
        for path in weights:
            with safe_open(path, framework="pt", device="cpu") as shard:
                for key in sorted(shard.keys()):
                    if key in seen:
                        raise ValueError(f"Duplicate tensor: {key}")
                    seen.add(key)
                    tensor = shard.get_tensor(key)
                    nbytes = tensor.numel() * tensor.element_size()
                    if tensors and size + nbytes > max_bytes:
                        save_file(tensors, stage / f"model.{count:02d}.safetensors")
                        count += 1
                        tensors.clear()
                        size = 0
                    tensors[key] = tensor
                    size += nbytes
        if not tensors:
            raise ValueError("No tensors found")
        save_file(tensors, stage / f"model.{count:02d}.safetensors")
        stage.rename(destination)
        return count + 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--max-shard-mib", type=int, default=2048, help="Target payload per file in MiB")
    args = parser.parse_args()
    count = shard_checkpoint(args.source, args.destination, args.max_shard_mib * 1024**2)
    print(f"Wrote {count} weight files to {args.destination}")
