"""Single-GPU greedy DFlash2, with ordinary/MTP controls and optional benchmark output."""

import argparse
from contextlib import nullcontext
from functools import partial
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import time


FIXTURES = Path(__file__).with_name("mtp-sampling-fixtures.json")
ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
EXPECTED_MODE = {"none": "off", "mtp": "mtp", "dflash2": "dflash2"}


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact_details(root, origin, filenames):
    repo, _, revision = origin.rpartition("@")
    return {
        "repo": repo,
        "revision": revision,
        "files_sha256": {name: file_sha256(root / name) for name in sorted(filenames)},
    }


def render_prompt(args):
    if args.fixture is None:
        return f"<|im_start|>user\n{args.prompt}<|im_end|>\n" + ASSISTANT_PREFIX, {"name": None}
    fixtures = json.loads(FIXTURES.read_text())
    for item in fixtures["fixtures"]:
        if item["name"] == args.fixture:
            prompt = "".join(
                f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in item["messages"]
            )
            return prompt + ASSISTANT_PREFIX, {
                "name": args.fixture,
                "revision": fixtures["revision"],
                "file_sha256": file_sha256(FIXTURES),
            }
    raise ValueError(f"No benchmark fixture named {args.fixture!r}.")


def prepare_drafter(source, block_size, scratch):
    """Apply a block-size override without changing the source checkpoint."""
    if block_size is None:
        return source
    config = json.loads((source / "config.json").read_text())
    config["dflash_config"]["block_size"] = block_size
    (scratch / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (scratch / "model.safetensors").symlink_to((source / "model.safetensors").resolve())
    return scratch


def runtime_details(config):
    import torch
    import eole

    checkout = Path(eole.__file__).resolve().parents[1]
    result = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "--show-toplevel", "HEAD"], capture_output=True, text=True
    )
    lines = result.stdout.splitlines()
    commit = lines[1] if result.returncode == 0 and len(lines) == 2 and Path(lines[0]) == checkout else None
    dirty = None
    if commit:
        dirty = (
            subprocess.run(["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--", "eole", "csrc"]).returncode
            != 0
        )
    packages = {}
    for package in ("flash-attn", "fla-core", "triton"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    gpu = torch.cuda.get_device_properties(config.gpu_ranks[0])
    return {
        "eole_commit": commit,
        "eole_runtime_modified": dirty,
        "eole_version": eole.__version__,
        "benchmark_script_sha256": file_sha256(Path(__file__)),
        "gpu": gpu.name,
        "gpu_memory_bytes": gpu.total_memory,
        "gpu_compute_capability": [gpu.major, gpu.minor],
        "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "packages": packages,
        "torch_compile": eole.EOLE_TORCH_COMPILE,
        "compile_mode": eole.EOLE_COMPILE_MODE,
        "triton_default_fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
    }


def measure(engine, prompt, mode, runs, warmup_tokens, synchronize, *, trace_request=nullcontext):
    """Report decode timing separately from output consistency."""
    predictor = engine.predictor
    limit = predictor.max_length
    try:
        predictor.max_length = min(limit, warmup_tokens)
        engine.infer_list([prompt])
    finally:
        predictor.max_length = limit
    timings, output_hashes = [], []
    for _ in range(runs):
        predictor.decode_timings = []
        synchronize()
        started = time.perf_counter()
        with trace_request():
            _, _, predictions = engine.infer_list([prompt])
        synchronize()
        wall_seconds = time.perf_counter() - started
        if len(predictor.decode_timings) != 1:
            raise RuntimeError("Expected one decode timing per repetition.")
        tokens, seconds = predictor.decode_timings[0]
        if tokens < 1 or not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError("Expected a positive decode token count and duration.")
        drafted = predictor._speculative_drafted_tokens
        observed = ("dflash2" if getattr(predictor, "dflash2", None) is not None else "mtp") if drafted else "off"
        if observed != EXPECTED_MODE[mode]:
            raise RuntimeError(f"Expected {EXPECTED_MODE[mode]} decoding, observed {observed}.")
        timings.append(
            {
                "decode_tokens": tokens,
                "decode_seconds": seconds,
                "decode_tokens_per_second": tokens / seconds,
                "wall_seconds": wall_seconds,
                "speculation_mode": observed,
                "drafted_tokens": drafted,
                "accepted_tokens": getattr(predictor, "_speculative_accepted_tokens", 0) if drafted else 0,
            }
        )
        output_hashes.append(hashlib.sha256(predictions[0][0].encode("utf-8")).hexdigest())
    return {
        "timing": {
            "method": "Eole first-to-last-token decode timing; excludes prefill, first token, and warmup",
            "warmup_runs": 1,
            "warmup_max_tokens": min(limit, warmup_tokens),
            "repetitions": timings,
            "median_decode_tokens_per_second": median(run["decode_tokens_per_second"] for run in timings),
        },
        "output_checks": {
            "text_sha256": output_hashes,
            "identical_text_across_repetitions": len(set(output_hashes)) == 1 if runs > 1 else None,
        },
    }


def benchmark_report(args, draft, config, prompt, fixture):
    target_files = ["config.json", "vocab.json"]
    target_files += [
        path.name
        for path in args.model.iterdir()
        if path.is_file() and (path.name.startswith("tokenizer") or path.name.endswith((".safetensors", ".model")))
    ]
    setting_names = (
        "compute_dtype",
        "gpu_ranks",
        "world_size",
        "batch_size",
        "beam_size",
        "n_best",
        "top_k",
        "top_p",
        "temperature",
        "seed",
        "max_length",
        "max_length_ratio",
        "context_length",
        "prefill_cache_size",
        "prefill_chunk_size",
        "self_attn_backend",
        "kv_cache_dtype",
        "self_speculative_num_tokens",
        "dflash2_quantization",
        "vocabulary_quantization",
        "vocabulary_quantization_group_size",
        "fuse_kvq",
        "fuse_gate",
        "profile",
    )
    settings = {key: getattr(config, key) for key in setting_names}
    settings["compute_dtype"] = str(config.compute_dtype).removeprefix("torch.")
    report = {
        "schema_version": 1,
        "mode": args.mode,
        "target": artifact_details(args.model, args.target_origin, target_files),
        "drafter": None,
        "fixture": fixture,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "settings": settings,
        "runtime": runtime_details(config),
    }
    if draft is not None:
        report["drafter"] = artifact_details(args.drafter, args.drafter_origin, ["config.json", "model.safetensors"])
        report["drafter"].update(
            effective_config_sha256=file_sha256(draft / "config.json"),
            block_size=json.loads((draft / "config.json").read_text())["dflash_config"]["block_size"],
            block_size_override=args.block_size,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Converted Eole target checkpoint")
    parser.add_argument("--drafter", type=Path, help="Local incoai/Qwen3.8-27B-DFlash2 HF checkpoint")
    parser.add_argument("--mode", choices=["none", "mtp", "dflash2"], default="dflash2")
    parser.add_argument("--drafter-quantization", choices=["none", "int8"], default="none")
    parser.add_argument("--vocabulary-quantization", choices=["none", "int8", "int4"], default="none")
    parser.add_argument("--block-size", type=int, help="Override the DFlash2 block size without editing the checkpoint")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--repeats", type=int, help="Defaults to 3 with --output, 2 for the interactive demo")
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument(
        "--prompt",
        default="Write a Python function that performs binary search in a sorted list. Explain its time complexity.",
    )
    prompt.add_argument("--fixture", help="Named fixture in mtp-sampling-fixtures.json")
    parser.add_argument("--output", type=Path, help="Write a benchmark JSON report instead of printing generations")
    parser.add_argument("--trace-cycles", action="store_true", help="Mark measured DFlash2 requests for Nsight Systems")
    parser.add_argument("--warmup-tokens", type=int, default=128, help="Output cap for the excluded warmup request")
    parser.add_argument("--target-origin", metavar="REPO@SHA", help="Source of the local target artifact")
    parser.add_argument("--drafter-origin", metavar="REPO@SHA", help="Source of the local drafter artifact")
    args = parser.parse_args()
    if args.trace_cycles and (not args.output or args.mode != "dflash2"):
        parser.error("--trace-cycles requires --mode dflash2 and --output")
    if args.repeats is None:
        args.repeats = 3 if args.output else 2
    if args.mode == "dflash2" and args.drafter is None:
        parser.error("--drafter is required for DFlash2")
    if args.block_size is not None and (args.mode != "dflash2" or args.block_size < 2):
        parser.error("--block-size requires DFlash2 and must be at least 2")
    if min(args.max_tokens, args.context_length, args.repeats, args.warmup_tokens) < 1:
        parser.error("Token limits, context length, and repetitions must be positive")
    if args.output:
        origins = [("--target-origin", args.target_origin)]
        if args.mode == "dflash2":
            origins.append(("--drafter-origin", args.drafter_origin))
        for option, origin in origins:
            if not origin or not re.fullmatch(r"[^@/]+/[^@/]+@[0-9a-f]{40}", origin):
                parser.error(f"{option} must be a Hugging Face repository and full commit SHA (REPO@SHA)")
        if args.output.exists():
            parser.error("--output must be a new file")

    import torch
    from eole.config.run import PredictConfig
    from eole.inference_engine import InferenceEnginePY

    prompt_text, fixture = render_prompt(args)
    with TemporaryDirectory(prefix="eole-dflash2-") as directory:
        draft = prepare_drafter(args.drafter, args.block_size, Path(directory)) if args.mode == "dflash2" else None
        config = PredictConfig(
            model_path=str(args.model),
            src="dummy",
            compute_dtype="bf16",
            gpu_ranks=[0],
            self_attn_backend="flash",
            batch_size=1,
            beam_size=1,
            n_best=1,
            top_k=1,
            top_p=0.0,
            temperature=1.0,
            seed=42,
            max_length=args.max_tokens,
            **({"max_length_ratio": 0} if args.output else {}),
            context_length=args.context_length,
            prefill_cache_size=0,
            prefill_chunk_size=1024,
            self_speculative_decoding=args.mode != "none",
            self_speculative_num_tokens=3,
            dflash2_model=str(draft) if draft is not None else None,
            dflash2_quantization=args.drafter_quantization,
            fuse_kvq=True,
            fuse_gate=True,
            report_time=True,
            vocabulary_quantization=args.vocabulary_quantization,
        )
        report = benchmark_report(args, draft, config, prompt_text, fixture) if args.output else None
        engine = InferenceEnginePY(config)
        try:
            if report is None:
                for _ in range(args.repeats):
                    _, _, predictions = engine.infer_list([prompt_text])
                    print(predictions[0][0].replace("｟newline｠", "\n"))
            else:
                trace_request = nullcontext
                if args.trace_cycles:
                    engine.predictor._trace_speculation = True
                    report["runtime"]["nvtx_cycles"] = True
                    trace_request = partial(torch.cuda.nvtx.range, "eole.dflash2.measured_request")
                report.update(
                    measure(
                        engine,
                        prompt_text,
                        args.mode,
                        args.repeats,
                        args.warmup_tokens,
                        torch.cuda.synchronize,
                        trace_request=trace_request,
                    )
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x", encoding="utf-8") as output:
                    json.dump(report, output, indent=2, allow_nan=False)
                    output.write("\n")
                print(f"Saved {args.output}")
        finally:
            engine.terminate()


if __name__ == "__main__":
    main()
