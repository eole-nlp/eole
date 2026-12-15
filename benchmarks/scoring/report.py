"""Compare two scoring runs without importing either inference stack."""

import argparse
import json
import math
import statistics
from pathlib import Path


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for index in order[i:j]:
            result[index] = (i + j - 1) / 2
        i = j
    return result


def compare(native, upstream):
    if (native["engine"], upstream["engine"]) != ("native", "upstream"):
        raise ValueError("Pass native then upstream")
    for field in ("metric", "checkpoint", "data_sha256"):
        if native[field] != upstream[field]:
            raise ValueError(f"Mismatched {field}")
    a, b = native["scores"], upstream["scores"]
    if not a or len(a) != len(b) or not all(map(math.isfinite, a + b)):
        raise ValueError("Expected paired finite scores")
    diff = [abs(x - y) for x, y in zip(a, b)]
    variable = len(set(a)) > 1 and len(set(b)) > 1
    result = dict(
        n=len(a),
        native_mean=statistics.mean(a),
        upstream_mean=statistics.mean(b),
        delta_system=abs(statistics.mean(a) - statistics.mean(b)),
        sentence_mae=statistics.mean(diff),
        sentence_max_abs=max(diff),
        pearson=statistics.correlation(a, b) if variable else None,
        spearman=statistics.correlation(ranks(a), ranks(b)) if variable else None,
    )
    for run in (native, upstream):
        result[run["engine"]] = {k: v for k, v in run.items() if k != "scores"}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.native.read_text()), json.loads(args.upstream.read_text())), indent=2))
