"""Measure DFlash2 block sizes in interleaved, fresh Python processes."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


RUNNER = Path(__file__).with_name("dflash2.py")


def sweep(args):
    """Write one report per child process, then summarize across process medians."""
    args.output_dir.mkdir(parents=True)
    command = [
        sys.executable,
        str(RUNNER),
        "--mode",
        "dflash2",
        "--model",
        str(args.model),
        "--target-origin",
        args.target_origin,
        "--drafter",
        str(args.drafter),
        "--drafter-origin",
        args.drafter_origin,
        "--fixture",
        args.fixture,
        "--max-tokens",
        str(args.max_tokens),
        "--context-length",
        str(args.context_length),
        "--warmup-tokens",
        str(args.warmup_tokens),
        "--repeats",
        str(args.repeats),
        "--drafter-quantization",
        args.drafter_quantization,
        "--vocabulary-quantization",
        args.vocabulary_quantization,
    ]
    blocks = args.block_sizes
    runs = []
    rates = {block: [] for block in blocks}
    for round_index in range(args.processes):
        offset = round_index % len(blocks)
        for block in blocks[offset:] + blocks[:offset]:
            name = f"round-{round_index + 1:02d}-block-{block}.json"
            path = args.output_dir / name
            subprocess.run(command + ["--block-size", str(block), "--output", str(path)], check=True)
            result = json.loads(path.read_text())
            rate = result["timing"]["median_decode_tokens_per_second"]
            rates[block].append(rate)
            runs.append({"round": round_index + 1, "block_size": block, "report": name, "median_decode_tok_s": rate})

    profiles = [
        {
            "block_size": block,
            "min_decode_tok_s": min(samples),
            "median_decode_tok_s": median(samples),
            "max_decode_tok_s": max(samples),
        }
        for block, samples in rates.items()
    ]
    summary = {
        "schema_version": 1,
        "processes_per_block": args.processes,
        "measured_repeats_per_process": args.repeats,
        "runs": runs,
        "profiles": profiles,
    }
    path = args.output_dir / "summary.json"
    with path.open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2, allow_nan=False)
        output.write("\n")
    for profile in profiles:
        print(
            f"Block {profile['block_size']}: {profile['min_decode_tok_s']:.1f} / "
            f"{profile['median_decode_tok_s']:.1f} / {profile['max_decode_tok_s']:.1f} "
            f"decode tok/s (min / median / max across {args.processes} processes)"
        )
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--target-origin", required=True, metavar="REPO@SHA")
    parser.add_argument("--drafter", type=Path, required=True)
    parser.add_argument("--drafter-origin", required=True, metavar="REPO@SHA")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for raw reports and summary")
    parser.add_argument("--block-sizes", nargs="+", type=int, required=True)
    parser.add_argument("--processes", type=int, default=3, help="Fresh processes per block size")
    parser.add_argument("--repeats", type=int, default=3, help="Measured repeats within each process")
    parser.add_argument("--fixture", default="scenario_code_python")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--context-length", type=int, default=64000)
    parser.add_argument("--warmup-tokens", type=int, default=128)
    parser.add_argument("--drafter-quantization", choices=["none", "int8"], default="int8")
    parser.add_argument("--vocabulary-quantization", choices=["none", "int8", "int4"], default="int8")
    args = parser.parse_args()
    if min(args.block_sizes) < 2 or len(set(args.block_sizes)) != len(args.block_sizes):
        parser.error("--block-sizes must contain distinct sizes of at least 2")
    if min(args.processes, args.repeats, args.max_tokens, args.context_length, args.warmup_tokens) < 1:
        parser.error("Process counts, repetition counts, and token limits must be positive")
    if args.output_dir.exists():
        parser.error("--output-dir must be a new directory")
    sweep(args)


if __name__ == "__main__":
    main()
