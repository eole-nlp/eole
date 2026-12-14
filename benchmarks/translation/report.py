"""Render only comparable translation profiles. Never collapse different outputs into one quality score."""

import argparse
import json
from pathlib import Path


def render(reports):
    if not reports:
        raise ValueError("Supply at least one report")
    spec = reports[0]["comparison"]
    lines = [
        f"## {spec['dataset']} ({spec['source']} → {spec['target']}, {spec['examples']} examples)",
        "",
        f"{spec['model']} · {spec['device']} · {spec['precision']} · greedy · batch {spec['batch_size']}",
        "",
        "| Engine | Sentences/s | Tokens/s | p50 ms | p95 ms | Peak MiB | BLEU | chrF | At cap | Empty |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    seen = set()
    for report in reports:
        if report["comparison"] != spec:
            differences = [
                k for k in spec.keys() | report["comparison"].keys() if spec.get(k) != report["comparison"].get(k)
            ]
            raise ValueError(f"Incompatible profiles: {', '.join(sorted(differences))}")
        engine = report["engine"]
        if engine in seen:
            raise ValueError(f"Duplicate report for {engine}")
        seen.add(engine)
        m = report["measurements"]
        if len(m["translations"]) != 1:
            raise ValueError(f"{engine} generated different outputs across repetitions. Inspect its JSON report.")
        out = next(iter(m["translations"].values()))
        peak = report["peak_device_mib"]
        lines.append(
            f"| {engine} | {m['median_sentences_s']:.2f} | {m['median_target_tokens_s']:.2f} | "
            f"{m['batch_p50_ms']:.1f} | {m['batch_p95_ms']:.1f} | {peak if peak is not None else 'n/a'} | "
            f"{out['bleu']:.2f} | {out['chrf']:.2f} | {out['at_cap']} | {out['empty']} |"
        )
    lines.extend(
        [
            "",
            "Warm generation from prepared IDs. Median rates over runs, pooled batch latencies. "
            "Peak sampled whole-device usage includes resident weights and any other processes.",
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
