"""Generate the pinned DFlash2 comparison from its checked-in JSON reports."""

import argparse
import json
from pathlib import Path
from statistics import median


DIRECTORY = Path(__file__).resolve().parent
START = "<!-- BEGIN PINNED CODE RESULTS -->"
END = "<!-- END PINNED CODE RESULTS -->"


def render_comparison():
    baseline_file = "code-baseline-result.json"
    dflash_file = "code-block10-result.json"
    baseline, dflash = (json.loads((DIRECTORY / name).read_text()) for name in (baseline_file, dflash_file))
    for field in ("fixture", "prompt_sha256", "target", "runtime"):
        if baseline[field] != dflash[field]:
            raise ValueError(f"Benchmark reports disagree on {field}.")
    settings = [
        {k: v for k, v in report["settings"].items() if k != "dflash2_quantization"} for report in (baseline, dflash)
    ]
    if settings[0] != settings[1] or dflash["drafter"]["block_size"] != 10:
        raise ValueError("Expected matched decode settings and a block-10 drafter.")
    timings = [report["timing"] for report in (baseline, dflash)]
    for field in ("method", "warmup_runs", "warmup_max_tokens"):
        if timings[0][field] != timings[1][field]:
            raise ValueError(f"Benchmark reports disagree on {field}.")
    rates = []
    for timing, mode in zip(timings, ("off", "dflash2"), strict=True):
        runs = timing["repetitions"]
        if len(runs) != 3 or any(run["speculation_mode"] != mode for run in runs):
            raise ValueError(f"Expected three measured {mode} runs.")
        rates.append(median(run["decode_tokens"] / run["decode_seconds"] for run in runs))
    greedy_rate, dflash_rate = rates
    runtime = baseline["runtime"]
    return f"""
Measured on {runtime["gpu"]} at Eole commit `{runtime["eole_commit"][:8]}`.

| Decoding mode | Median decode tok/s | Relative to greedy |
| --- | ---: | ---: |
| [Greedy baseline]({baseline_file}) | {greedy_rate:.1f} | 1.00× |
| [DFlash2 block 10]({dflash_file}) | {dflash_rate:.1f} | {dflash_rate / greedy_rate:.2f}× |
""".strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the README does not match the reports")
    args = parser.parse_args()
    readme = DIRECTORY / "README.md"
    current = readme.read_text()
    before, middle = current.split(START)
    _, after = middle.split(END)
    updated = f"{before}{START}\n\n{render_comparison()}\n\n{END}{after}"
    if args.check:
        if current != updated:
            parser.exit(1, "Run python recipes/qwen38/dflash2/render_results.py to refresh the benchmark table.\n")
    else:
        readme.write_text(updated)


if __name__ == "__main__":
    main()
