"""Run paired GPU workloads in isolated processes and publish aggregate evidence."""

import argparse
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import subprocess
import sys
from importlib.metadata import version

from benchmarks.parity.compare import compare_audio, compare_scoring, compare_trace, finite
from benchmarks.parity.identity import checkpoint
from benchmarks.translation.measure import digest

REGISTRY = json.loads(Path(__file__).with_name("models.json").read_text())
FIXTURE = Path("recipes/wmt17/smoke")


def summarize(task, reports):
    if task in ("translation", "mtp"):
        ref, trial = reports
        result = compare_trace(ref, trial)
        if task == "translation":
            return result, {"bf16_tokens_s": ref["tokens_s"], "int8_tokens_s": trial["tokens_s"]}, ref["inputs"]
        return result, {}, ref["inputs"]
    if task == "scoring":
        ref, trial = reports
        return (
            compare_scoring(ref, trial),
            {"fp32_segments_s": ref["segments_per_second"], "fp16_segments_s": trial["segments_per_second"]},
            ref["data_sha256"],
        )
    hf, one, four = reports
    return (
        {"backend": compare_audio(hf, one), "batching": compare_audio(one, four)},
        {
            "transformers_rtfx": hf["measurements"]["median_rtfx"],
            "batch1_rtfx": one["measurements"]["median_rtfx"],
            "batch4_rtfx": four["measurements"]["median_rtfx"],
        },
        digest([one["comparison"], one["snapshot"]]),
    )


def commands(task, spec, model, assets):
    if task in ("translation", "mtp"):
        base = ["-m", "benchmarks.parity.trace", "--model", model]
        if task == "translation":
            base.extend(
                [
                    "--prompts",
                    FIXTURE / "train.en",
                    "--references",
                    FIXTURE / "train.de",
                    "--limit",
                    "48",
                    "--repeats",
                    "3",
                ]
            )
            modes = ["greedy", "int8"]
        else:
            base.extend(["--limit", "512"])
            modes = ["greedy", "mtp"]
        return [base + ["--mode", mode] for mode in modes]
    if task == "scoring":
        return [
            [
                "benchmarks/scoring/run.py",
                "--engine",
                "native",
                "--model",
                model,
                "--metric",
                "kiwi",
                "--device",
                "cuda",
                "--src",
                FIXTURE / "train.en",
                "--mt",
                FIXTURE / "train.de",
                "--checkpoint",
                spec["source"],
                "--dtype",
                dtype,
            ]
            for dtype in ("fp32", "fp16")
        ]
    base = [
        "-m",
        "benchmarks.audio.run",
        "--snapshot",
        assets["snapshot"],
        "--model",
        spec["source"],
        "--data",
        assets["data"],
    ]
    return [base + ["--engine", "transformers"]] + [
        base + ["--engine", "eole", "--weights", model, "--batch-size", str(n)] for n in (1, 4)
    ]


def run_task(task, spec, assets, root):
    model = Path(assets["model"]).resolve()
    identity = checkpoint(model)
    if [v for k, v in identity.items() if k.endswith(".safetensors")] != [spec["weights_sha256"]]:
        raise ValueError(f"{task}: converted weights differ from registry. Verify origin and supply a local registry.")
    reports = []
    for profile, command in zip(spec["profiles"], commands(task, spec, model, assets), strict=True):
        output = root / f"{task}-{profile}.json"
        subprocess.run(
            [sys.executable, *command, "--output", output],
            check=True,
            timeout=900,
            env={**os.environ, "EOLE_TORCH_COMPILE": "0", "HF_HUB_OFFLINE": "1"},
        )
        report = json.loads(output.read_text())
        if task in ("translation", "mtp") and report["model"] != identity:
            raise ValueError(f"{task}: checkpoint changed during measurement")
        if task == "audio" and report["comparison"]["revision"] != spec["revision"]:
            raise ValueError("Check Whisper snapshot revision and local Hub config.json.metadata")
        reports.append(report)
    quality, rates, inputs = summarize(task, reports)
    # Include the fixed decoding/timing settings, excluding machine-local paths.
    inputs = digest(
        [
            inputs,
            [
                [str(arg) for arg in cmd]
                for cmd in commands(task, spec, "MODEL", dict(snapshot="SNAPSHOT", data="DATA"))
            ],
        ]
    )
    if rates and min(finite(list(rates.values()))) <= 0:
        raise ValueError("Expected positive throughput")
    return dict(
        model=spec["source"],
        revision=spec["revision"],
        checkpoint=digest(identity),
        inputs=inputs,
        profiles=spec["profiles"],
        quality=quality,
        rates=rates,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=Path(__file__).with_name("models.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=REGISTRY, default=["translation", "scoring", "audio"])
    args = parser.parse_args()
    import torch

    assets = json.loads(args.assets.read_text())
    registry = json.loads(args.registry.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        packages={
            name: version(name)
            for name in (
                "transformers",
                "sacrebleu",
                "flash-attn",
                "fla-core",
                "tokenizers",
                "torchcodec",
                "jiwer",
                "whisper-normalizer",
            )
        },
    )
    report = dict(
        schema=1,
        recorded_at=datetime.now(timezone.utc).isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        environment=env,
        tasks={},
    )
    for task in args.tasks:
        report["tasks"][task] = run_task(task, registry[task], assets[task], args.output)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
