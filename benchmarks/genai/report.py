"""Render matched Gemma generation profiles as Markdown."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from benchmarks.translation.measure import percentile


def summarize(report):
    spec, batch, runs = report["comparison"], report["batch"], report["runs"]
    size = len(spec["prompts"])
    if size != 4 or batch not in (1, 4) or len(runs) != spec["repeats"] or not runs:
        raise ValueError("Incomplete profile")
    rates, times, caps = [], [], 0
    for run in runs:
        seconds = run["seconds"]
        if len(seconds) != size // batch or any(not isfinite(t) or t <= 0 for t in seconds):
            raise ValueError("Invalid batch timings")
        ids = run["ids"]
        if len(ids) != size or any(
            not 0 < len(row) <= spec["limit"] or set(row).intersection(spec["stops"]) for row in ids
        ):
            raise ValueError("Invalid generated sequences")
        times.extend(seconds)
        rates.append(sum(map(len, ids)) / sum(seconds))
        caps += sum(len(row) == spec["limit"] for row in ids)
    stable = all(run["ids"] == runs[0]["ids"] for run in runs)
    return median(rates), median(times) * 1000, percentile(times, 0.95) * 1000, caps, stable


def engine_label(report):
    options = report.get("environment", {}).get("eole_options", {})
    if report["engine"] == "eole" and options.get("cpu_backend") == "onednn":
        return "eole (oneDNN)"
    return report["engine"]


def render(reports):
    spec = reports[0]["comparison"]
    seen = set()
    weights = {}
    engines = {engine_label(r) for r in reports}
    reference = next(name for name in ("transformers", "ct2", "eole", "eole (oneDNN)", "vllm") if name in engines)
    baselines = {r["batch"]: r["runs"][0]["ids"] for r in reports if engine_label(r) == reference and r["runs"]}
    lines = [
        "| Engine | Batch | Output tok/s | First pass tokens | p50 ms | p95 ms | "
        f"Cap hits | Stable IDs | Exact vs {reference} |",
        "|:--|--:|--:|--:|--:|--:|--:|:--|--:|",
    ]
    for report in reports:
        name, batch = report["engine"], report["batch"]
        if report["comparison"] != spec or weights.setdefault(name, report["weights"]) != report["weights"]:
            raise ValueError("Mismatched inputs, settings, device or weights")
        name = engine_label(report)
        if (name, batch) in seen:
            raise ValueError("Duplicate engine and batch")
        seen.add((name, batch))
        rate, p50, p95, caps, stable = summarize(report)
        exact = "—"
        if batch in baselines:
            matches = sum(a == b for a, b in zip(report["runs"][0]["ids"], baselines[batch]))
            exact = f"{matches}/4"
        tokens = sum(map(len, report["runs"][0]["ids"]))
        lines.append(
            f"| {name} | {batch} | {rate:.2f} | {tokens} | {p50:.1f} | {p95:.1f} | {caps} | "
            f"{'yes' if stable else 'no'} | {exact} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    print(render([json.loads(path.read_text(encoding="utf-8")) for path in args.reports]))


if __name__ == "__main__":
    main()
