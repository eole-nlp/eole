"""Globally shuffle aligned training lines once, preserving their bytes."""

import argparse
import random
from pathlib import Path


def shuffle_pairs(directory: Path, seed: int = 1234) -> None:
    paths = [directory / f"train.{lang}" for lang in ("en", "de")]
    # Use one permutation for both files. Load only one language at a time.
    counts = []
    for path in paths:
        with path.open("rb") as stream:
            counts.append(sum(1 for _ in stream))
    if not counts[0] or counts[0] != counts[1]:
        raise ValueError(f"Expected nonempty aligned training files, got {counts}")
    order = list(range(counts[0]))
    random.Random(seed).shuffle(order)
    for path in paths:
        with path.open("rb") as src:
            lines = src.readlines()
        if not lines[-1].endswith(b"\n"):
            lines[-1] += b"\n"
        with path.with_suffix(path.suffix + ".part").open("wb") as dst:
            dst.writelines(lines[i] for i in order)
        del lines
    for path in paths:
        path.with_suffix(path.suffix + ".part").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    shuffle_pairs(parser.parse_args().directory)
