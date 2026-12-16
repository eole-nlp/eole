"""Render only comparable transcription profiles. Never collapse different
outputs into one quality score."""

import argparse
import json
from pathlib import Path


def render(reports):
    if not reports:
        raise ValueError("Supply at least one report")
    spec = reports[0]["comparison"]
    cer = "cer" in next(iter(reports[0]["measurements"]["transcripts"].values()))
    language = spec["language"] or "auto"
    columns = ["Engine", "RTFx", "Files/s", "p50 ms", "p95 ms", "Peak MiB", "WER"]
    if cer:
        columns.append("CER")
    columns.extend(["Empty", "Capped"])
    lines = [
        f"## {spec['dataset']} ({language} → text, {spec['examples']} clips, "
        f"{spec['audio_seconds']:.0f}s of audio)",
        "",
        f"{spec['model']} · {spec['device']} · {spec['precision']} · greedy · batch {spec['batch_size']}",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---:|" * len(columns),
    ]
    seen = set()
    for report in reports:
        if report["comparison"] != spec:
            differences = [
                key
                for key in spec.keys() | report["comparison"].keys()
                if spec.get(key) != report["comparison"].get(key)
            ]
            raise ValueError(f"Incompatible profiles: {', '.join(sorted(differences))}")
        engine = report["engine"]
        if engine in seen:
            raise ValueError(f"Duplicate report for {engine}")
        seen.add(engine)
        m = report["measurements"]
        if len(m["transcripts"]) != 1:
            raise ValueError(f"{engine} generated different transcripts across repetitions. Inspect its JSON report.")
        out = next(iter(m["transcripts"].values()))
        peak = report["peak_device_mib"]
        values = [
            engine,
            f"{m['median_rtfx']:.2f}",
            f"{m['median_files_s']:.2f}",
            f"{m['batch_p50_ms']:.1f}",
            f"{m['batch_p95_ms']:.1f}",
            str(peak) if peak is not None else "n/a",
            f"{out['wer']:.2f}",
        ]
        if cer:
            values.append(f"{out['cer']:.2f}")
        values.append(str(out["empty"]))
        values.append(str(out["capped"]) if out["counts_available"] else "n/a")
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "Warm transcription of the frozen clips. Median rates over runs, pooled batch "
            "latencies. Peak sampled whole-device usage includes resident weights and any "
            "other processes. Timing covers each engine's own feature extraction through "
            "decoded text; frozen file decoding is outside the timer.",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print(render([json.loads(path.read_text(encoding="utf-8")) for path in args.reports]))


if __name__ == "__main__":
    main()
