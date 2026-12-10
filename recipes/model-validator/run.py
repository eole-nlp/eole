"""Smoke-test one pinned Hugging Face checkpoint with generation or native COMET scoring."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import eole
from huggingface_hub import HfApi, snapshot_download
import torch


ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_FILES = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.model", "*.jinja"]
DEFAULT_PROMPT = "Machine translation is useful because"
SCORE_FIXTURES = ROOT / "recipes/wmt17/smoke"


def eole_commit():
    source_root = Path(eole.__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "--show-toplevel", "HEAD"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None
    if result.returncode == 0:
        root, commit = result.stdout.splitlines()
        if Path(root).resolve() == source_root:
            return commit
    return None


def run_cli(directory, stage, args):
    log = directory / f"{stage}.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [sys.executable, "-m", "eole.bin.main", *args],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, "EOLE_TORCH_COMPILE": "0"},
        )
    if result.returncode:
        raise RuntimeError(f"Eole exited with status {result.returncode}. See {log}.")
    return {"log": log.name}


def run_stage(directory, report, stage, action):
    start = time.monotonic()
    report["stages"][stage] = {"status": "running"}
    try:
        details = action()
        report["stages"][stage] = {"status": "passed", **details}
    except Exception as error:
        report["stages"][stage] = {"status": "failed", "error": str(error)}
        raise
    finally:
        report["stages"][stage]["seconds"] = round(time.monotonic() - start, 3)
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return details


def score_comet(directory, snapshot, predict_args):
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    model = config.get("model") if isinstance(config, dict) else None
    if (
        not isinstance(model, dict)
        or model.get("architecture") != "transformer_encoder_scorer"
        or model.get("scoring_type") != "comet"
    ):
        raise ValueError("Scoring smoke requires a native Eole COMET checkpoint.")

    source = SCORE_FIXTURES / "test.en"
    hypothesis = SCORE_FIXTURES / "test.de"
    pair_count = len(source.read_text(encoding="utf-8").splitlines())
    if not pair_count or len(hypothesis.read_text(encoding="utf-8").splitlines()) != pair_count:
        raise ValueError("Scoring fixtures must contain the same nonzero number of source and hypothesis lines.")

    output = directory / "scores.txt"
    details = run_cli(
        directory,
        "score",
        [
            "predict",
            *predict_args,
            "--model_path",
            str(snapshot),
            "--src",
            str(source),
            "--tgt",
            str(hypothesis),
            "--with_score",
            "--score_level",
            "segment",
            "--output",
            str(output),
        ],
    )
    lines = output.read_text(encoding="utf-8").splitlines() if output.is_file() else []
    if len(lines) != pair_count:
        raise ValueError(f"Expected {pair_count} segment scores, got {len(lines)}. See score.log.")
    try:
        scores = [float(line) for line in lines]
    except ValueError:
        raise ValueError("Expected one numeric score per segment. See scores.txt.") from None
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Expected finite segment scores. See scores.txt.")
    return {**details, "scores": output.name, "pairs": pair_count}


def validate(args):
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    scoring = args.task == "score"
    default_gpu_dtype = "fp16" if scoring else "bf16"
    dtype = args.dtype or ("fp32" if args.device == "cpu" else default_gpu_dtype)
    model_dir = directory / "checkpoint"
    input_path = directory / "prompt.txt"
    output_path = directory / "prediction.txt"
    report = {
        "model_id": args.model_id,
        "task": args.task,
        "requested_revision": args.revision,
        "resolved_revision": None,
        "eole_version": eole.__version__,
        "eole_commit": eole_commit(),
        "torch_version": str(torch.__version__),
        "device": {"requested": args.device},
        "dtype": dtype,
        "self_attn_backend": "pytorch",
        "stages": {
            stage: {"status": "not_run"} for stage in ("prepare", "download", "convert", "generate", "mmlu", "score")
        },
    }
    skipped = ("convert", "generate", "mmlu") if scoring else ("score",)
    if not scoring and not args.mmlu:
        skipped += ("mmlu",)
    for stage in skipped:
        report["stages"][stage] = {"status": "skipped"}

    def prepare():
        if args.device != "cpu":
            index = int(args.device.split(":")[1])
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise ValueError(f"{args.device} is not visible. Select a visible CUDA device or use --device cpu.")
            report["device"]["name"] = torch.cuda.get_device_name(index)
        if scoring:
            return {"fixtures": str(SCORE_FIXTURES.relative_to(ROOT))}
        prompt = args.prompt_file.read_text(encoding="utf-8").strip() if args.prompt_file else DEFAULT_PROMPT
        if not prompt or len(prompt.splitlines()) != 1:
            raise ValueError("The prompt must contain exactly one nonempty input line.")
        input_path.write_text(prompt + "\n", encoding="utf-8")
        return {"prompt": input_path.name}

    def download():
        revision = HfApi().model_info(args.model_id, revision=args.revision).sha
        if not revision:
            raise ValueError("Hugging Face did not return a checkpoint commit SHA.")
        report["resolved_revision"] = revision
        snapshot = snapshot_download(args.model_id, revision=revision, allow_patterns=SNAPSHOT_FILES)
        return {"source_snapshot": str(snapshot)}

    device_args = [] if args.device == "cpu" else ["--gpu_ranks", str(int(args.device.split(":")[1]))]
    predict_args = [
        "--compute_dtype",
        dtype,
        "--self_attn_backend",
        "pytorch",
        "--batch_size",
        "1",
        "--batch_type",
        "sents",
        *device_args,
    ]

    def generate():
        details = run_cli(
            directory,
            "generate",
            [
                "predict",
                *predict_args,
                "--src",
                str(input_path),
                "--output",
                str(output_path),
                "--max_length",
                str(args.max_tokens),
                "--max_length_ratio",
                "0",
                "--beam_size",
                "1",
                "--n_best",
                "1",
                "--min_length",
                "0",
                "--top_k",
                "1",
                "--top_p",
                "0",
                "--seed",
                "42",
            ],
        )
        if not output_path.is_file() or not output_path.read_text(encoding="utf-8").strip():
            raise ValueError("Prediction wrote no nonempty continuation. See generate.log.")
        return {**details, "prediction": output_path.name}

    run_stage(directory, report, "prepare", prepare)
    snapshot = run_stage(directory, report, "download", download)["source_snapshot"]
    if scoring:
        run_stage(directory, report, "score", lambda: score_comet(directory, Path(snapshot), predict_args))
        return directory / "report.json"

    predict_args.extend(["--model_path", str(model_dir)])
    run_stage(
        directory,
        report,
        "convert",
        lambda: run_cli(
            directory,
            "convert",
            ["convert", "HF", "--model_dir", snapshot, "--output", str(model_dir), "--dtype", dtype],
        ),
    )
    run_stage(directory, report, "generate", generate)
    if args.mmlu:

        def evaluate():
            details = run_cli(
                directory, "mmlu", ["tools", "run_mmlu", *predict_args, "--data_dir", str(ROOT / "recipes/mmlu/data")]
            )
            result = model_dir / "mmlu_results.json"
            if not result.is_file():
                raise ValueError("MMLU wrote no results file. See mmlu.log.")
            return {**details, "results": result.relative_to(directory).as_posix()}

        run_stage(directory, report, "mmlu", evaluate)
    return directory / "report.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id", help="Hugging Face checkpoint repository ID.")
    parser.add_argument(
        "--task",
        choices=("generate", "score"),
        default="generate",
        help="Generate text or score two translation pairs with native COMET.",
    )
    parser.add_argument("--revision", default="main", help="Hub commit, tag, or branch (default: main).")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for outputs and the report.")
    parser.add_argument("--device", default="cpu", help="cpu or a visible CUDA device such as cuda:0 (default: cpu).")
    parser.add_argument(
        "--dtype",
        choices=("fp32", "bf16", "fp16"),
        help="Default: fp32 on CPU; on CUDA, bf16 for generation or fp16 for scoring.",
    )
    parser.add_argument("--prompt-file", type=Path, help="Optional text file with one formatted input line.")
    parser.add_argument("--max-tokens", type=int, default=32, help="Maximum number of generated tokens (default: 32).")
    parser.add_argument("--mmlu", action="store_true", help="Also run the full bundled MMLU evaluation.")
    args = parser.parse_args()
    if args.device != "cpu" and not re.fullmatch(r"cuda:[0-9]+", args.device):
        parser.error("--device must be cpu or cuda:N.")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive.")
    if args.task == "score" and (args.prompt_file or args.mmlu):
        parser.error("--prompt-file and --mmlu are generation options.")
    try:
        print(f"Report: {validate(args)}")
    except Exception as error:
        print(f"Checkpoint smoke failed: {error}", file=sys.stderr)
        report = args.output_dir.resolve() / "report.json"
        if report.is_file() and not isinstance(error, FileExistsError):
            print(f"Report: {report}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
