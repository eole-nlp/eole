"""Append one aggregate report and compare only against matching workloads."""

import argparse
import json
from pathlib import Path
from statistics import median

from benchmarks.parity.compare import finite


def series(name, task):
    """Metric -> (value, higher is better, absolute tolerance or None for relative speed)."""
    metrics = {key: (value, True, None) for key, value in task["rates"].items()}
    q = task["quality"]
    if name == "audio":
        metrics["HF WER"] = q["backend"]["reference_wer"], False, 0.5
        metrics["Eole WER (1)"] = q["backend"]["candidate_wer"], False, 0.5
        metrics["Eole WER (4)"] = q["batching"]["candidate_wer"], False, 0.5
    elif name == "scoring":
        metrics["max score error"] = q["max_absolute_error"], False, 0.001
    elif name == "translation":
        metrics["BF16 chrF"] = q["reference_chrf"], True, 0.5
        metrics["INT8 chrF"] = q["candidate_chrf"], True, 0.5
    elif name == "mtp":
        metrics["acceptance"] = q["acceptance"], True, 0.05
        metrics["token matches"] = q["token_matches"], True, 0
    return metrics


def compatible(old, report, name):
    if any(old[key] != report[key] for key in ("schema", "environment")) or name not in old["tasks"]:
        return False
    return all(
        old["tasks"][name][k] == report["tasks"][name][k]
        for k in ("checkpoint", "model", "revision", "inputs", "profiles")
    )


def render(report, history):
    lines = [
        f"## {report['commit'][:12]} · {report['environment']['gpu']}",
        "",
        "| Workload | Metric | Current | Prior median | Change |",
        "|---|---|---:|---:|---:|",
    ]
    flags = []
    for name, task in report["tasks"].items():
        prior = [r for r in history if compatible(r, report, name)][-3:]
        for metric, (value, higher, tolerance) in series(name, task).items():
            finite([value])
            baseline = delta = "—"
            if prior:
                previous = median(finite([series(name, r["tasks"][name])[metric][0] for r in prior]))
                baseline = f"{previous:.5g}"
                change = value - previous
                if tolerance is None:
                    if min(previous, value) <= 0:
                        raise ValueError("Invalid throughput")
                    change /= previous
                    delta = f"{change:+.1%}"
                    tolerance = 0.05
                else:
                    delta = f"{change:+.5g}"
                if (change if higher else -change) < -tolerance:
                    flags.append(f"{name} {metric}")
                    delta += " ⚠"
            lines.append(f"| {name} | {metric} | {value:.5g} | {baseline} | {delta} |")
    lines += ["", "Compared with up to three prior matching runs. A dash means no compatible baseline."]
    if flags:
        lines += ["", "Review " + ", ".join(flags) + " before drawing conclusions."]
    return "\n".join(lines) + "\n", flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("--strict", action="store_true", help="Exit 1 and do not append flagged results")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    history = json.loads(args.history.read_text()) if args.history.exists() else []
    text, flags = render(report, history)
    print(text)
    if flags and args.strict:
        raise SystemExit(1)
    args.history.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.history.with_suffix(".tmp")
    tmp.write_text(json.dumps(history[-29:] + [report], allow_nan=False) + "\n")
    tmp.replace(args.history)


if __name__ == "__main__":
    main()
