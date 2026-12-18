"""Benchmark Inkling with the shared Qwen code, English and translation fixtures."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton

from eole import EOLE_COMPILE_MODE, EOLE_TORCH_COMPILE
from eole.config.run import PredictConfig
from eole.inference_engine import InferenceEnginePY
from recipes.inkling2.predict import render_messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("plain", "dspark3", "dspark7"), default="plain")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--native-fp4", action="store_true")
    parser.add_argument("--context-length", type=int, default=64000)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--warmup-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.max_tokens, args.warmup_tokens, args.repeats, args.context_length) < 1:
        parser.error("Token limits, context length and repeats must be positive")
    fixture_path = Path(__file__).resolve().parents[1] / "qwen38/mtp-sampling-fixtures.json"
    bundle = json.loads(fixture_path.read_text())
    config = PredictConfig(
        model_path=[args.model],
        src="dummy",
        batch_size=1,
        beam_size=1,
        top_k=1,
        top_p=0,
        temperature=1,
        seed=42,
        max_length=args.max_tokens,
        max_length_ratio=0,
        context_length=args.context_length,
        gpu_ranks=[args.gpu],
        compute_dtype="bf16",
        dspark=args.mode != "plain",
        block_float_expert_backend="native_fp4" if args.native_fp4 else "weight_only",
        self_speculative_num_tokens=3 if args.mode == "dspark3" else 7,
        relative_attention_backend="fused",
        prefill_cache_size=0,
        vocabulary_quantization="none",
        report_time=True,
    )
    report = {
        "mode": args.mode,
        "expert_backend": config.block_float_expert_backend,
        "model": args.model,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(args.gpu),
        "compile_enabled": EOLE_TORCH_COMPILE,
        "compile_mode": EOLE_COMPILE_MODE,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "fixture_revision": bundle["revision"],
        "fixture_sha256": hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
        "context_length": args.context_length,
        "max_tokens": args.max_tokens,
        "warmup_tokens": min(args.warmup_tokens, args.max_tokens),
        "vocabulary_quantization": "none",
        "reasoning_effort": "none",
        "phase_profiling": False,
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    engine = InferenceEnginePY(config)
    predictor = engine.predictor
    # Match the Qwen reference benchmark: retain first/last-token timing,
    # but omit speculative phase CUDA events in this isolated process.
    predictor_type = type(predictor)
    original_profile = vars(predictor_type).get("_mtp_profile_enabled")
    predictor_type._mtp_profile_enabled = property(lambda self: False, lambda self, enabled: None)
    try:
        for fixture in bundle["fixtures"]:
            prompt = render_messages(config.chat_template, fixture["messages"], "none")
            predictor.max_length = report["warmup_tokens"]
            engine.infer_list([prompt])
            predictor.max_length = args.max_tokens
            for repeat in range(args.repeats):
                torch.cuda.reset_peak_memory_stats(args.gpu)
                started = perf_counter()
                _, _, predictions = engine.infer_list([prompt])
                torch.cuda.synchronize(args.gpu)
                tokens, seconds = predictor.decode_timings[-1]
                drafted = getattr(predictor, "_speculative_drafted_tokens", 0)
                accepted = getattr(predictor, "_speculative_accepted_tokens", 0)
                if args.mode != "plain" and drafted == 0:
                    raise RuntimeError("DSpark did not draft tokens; refusing to report a fallback benchmark")
                text = predictions[0][0]
                row = {
                    "fixture": fixture["name"],
                    "repeat": repeat + 1,
                    "decode_tokens": tokens,
                    "decode_seconds": seconds,
                    "tps": tokens / seconds,
                    "wall_seconds": perf_counter() - started,
                    "accepted": accepted,
                    "drafted": drafted,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated(args.gpu) / 2**30,
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "text": text,
                }
                report["results"].append(row)
                args.output.write_text(json.dumps(report, indent=2))
                print("RESULT", json.dumps({k: v for k, v in row.items() if k != "text"}), flush=True)
        report["median_tps"] = {
            fixture["name"]: median(row["tps"] for row in report["results"] if row["fixture"] == fixture["name"])
            for fixture in bundle["fixtures"]
        }
        args.output.write_text(json.dumps(report, indent=2))
        print("MEDIANS", json.dumps(report["median_tps"]), flush=True)
    finally:
        if original_profile is None:
            del predictor_type._mtp_profile_enabled
        else:
            predictor_type._mtp_profile_enabled = original_profile
        engine.terminate()


if __name__ == "__main__":
    main()
