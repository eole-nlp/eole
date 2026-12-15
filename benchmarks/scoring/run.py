"""Measure one scoring backend on aligned text files."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import torch


def read_data(metric, src, mt, ref):
    if (ref is None) != (metric in ("kiwi", "metricx-qe")):
        raise ValueError("Supply --ref exactly for comet, xcomet and metricx")
    fields = {
        k: Path(p).read_text(encoding="utf8").splitlines() for k, p in (("src", src), ("mt", mt), ("ref", ref)) if p
    }
    if not fields["src"] or len(set(map(len, fields.values()))) != 1:
        raise ValueError("Expected nonempty aligned input files")
    return [dict(zip(fields, row)) for row in zip(*fields.values())]


def measure(predict, data, batch_size, repeats, device):
    def run():
        scores = []
        for i in range(0, len(data), batch_size):
            batch = data[i : i + batch_size]
            values = predict(batch)
            if len(values) != len(batch):
                raise ValueError("Expected one score per segment")
            scores.extend(map(float, values))
        return scores

    predict(data[:batch_size])
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        scores = run()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return dict(
        scores=scores,
        seconds=times,
        segments_per_second=len(data) / statistics.median(times),
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["native", "upstream"], required=True)
    parser.add_argument("--metric", choices=["comet", "kiwi", "xcomet", "metricx", "metricx-qe"], required=True)
    for name in ("model", "src", "mt", "output", "checkpoint"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--ref")
    parser.add_argument("--tokenizer", default="google/mt5-large")
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch_size, args.repeats, args.max_length) < 1:
        parser.error("Sizes and repetitions must be positive")
    data = read_data(args.metric, args.src, args.mt, args.ref)
    import engines

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    predict = getattr(engines, args.engine)(args, dtype)
    with torch.inference_mode():
        result = measure(predict, data, args.batch_size, args.repeats, args.device)
    versions = {}
    for package in ("eole", "torch", "transformers", "unbabel-comet"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    result.update(
        vars(args),
        versions=versions,
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        data_sha256=hashlib.sha256(json.dumps(data).encode()).hexdigest(),
    )
    Path(args.output).write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
