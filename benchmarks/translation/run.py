"""Benchmark one resident engine and one batch size in a fresh process."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Event
from time import perf_counter

from recipes.translategemma.translate import MODEL, REVISION, EoleTranslator, HFTranslator, prompt_ids, stop_ids

from .engines import CTranslate2Translator, VLLMTranslator
from .measure import digest, measure


ENGINES = {
    "eole": EoleTranslator,
    "transformers": HFTranslator,
    "ct2": CTranslate2Translator,
    "vllm": VLLMTranslator,
}


def artifacts(folder):
    result = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix in {".json", ".jinja", ".model", ".safetensors", ".bin"}:
            with path.open("rb") as stream:
                result[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not any(name.endswith((".bin", ".safetensors")) for name in result):
        raise ValueError(f"No weights in {folder}")
    return result


def environment():
    packages = {}
    for package in ("eole", "torch", "transformers", "tokenizers", "ctranslate2", "vllm", "sacrebleu", "nvidia-ml-py"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    return dict(
        python=platform.python_version(),
        system=platform.platform(),
        packages=packages,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
        compile=os.getenv("EOLE_TORCH_COMPILE"),
    )


@contextmanager
def device_monitor(device, report):
    """Sample whole-device memory during warmup and measurement, including resident weights."""
    import torch

    if device == "cpu":
        report["comparison"].update(device=platform.processor() or platform.machine(), precision="float32")
        yield lambda: None
        return

    import pynvml as nv

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    uuid = str(props.uuid).removeprefix("GPU-")
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + uuid)
        report["comparison"].update(
            device=props.name, gpu_id=digest(uuid), precision="bfloat16", driver=nv.nvmlSystemGetDriverVersion()
        )
        report["environment"]["torch_cuda"] = torch.version.cuda
        stop = Event()

        def sample():
            peak = 0
            while True:
                peak = max(peak, nv.nvmlDeviceGetMemoryInfo(handle).used)
                if stop.wait(0.02):
                    return max(peak, nv.nvmlDeviceGetMemoryInfo(handle).used) // (1024**2)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(sample)
            try:
                yield torch.cuda.synchronize
            finally:
                stop.set()
                report["peak_device_mib"] = future.result()
    finally:
        nv.nvmlShutdown()


def benchmark(args):
    from transformers import AutoTokenizer

    corpus = json.loads(args.data.read_text(encoding="utf-8"))
    src, tgt = corpus["source"], corpus["target"]
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot)
    prompts = [prompt_ids(tokenizer, src, tgt, row["source"]) for row in corpus["examples"]]
    if not prompts or max(map(len, prompts)) + args.limit > 4096:
        raise ValueError("Expected nonempty data with prompt plus generation within 4096 tokens")
    if args.engine == "eole" and max(map(len, prompts)) + args.limit > args.eole_context_length:
        raise ValueError(f"Prompt plus generation exceeds Eole's {args.eole_context_length}-token context")
    settings = dict(
        batch_size=args.batch_size,
        limit=args.limit,
        warmups=args.warmups,
        repeats=args.repeats,
        tokenize=args.tokenize or {"zh": "zh", "ja": "char", "ko": "char"}.get(tgt, "13a"),
    )
    if not 1 <= args.batch_size <= len(prompts) or min(args.limit, args.repeats) < 1 or args.warmups < 0:
        raise ValueError("Invalid batch size, generation cap or run count")
    snapshot = artifacts(args.snapshot)
    metadata = args.snapshot / ".cache/huggingface/download/config.json.metadata"
    revision = metadata.read_text().splitlines()[0] if metadata.is_file() else None
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        revision = None
    spec = dict(
        model=MODEL if revision == REVISION else "local Gemma snapshot",
        revision=revision,
        snapshot_sha256=digest(snapshot),
        dataset=corpus["dataset"],
        source=src,
        target=tgt,
        examples=len(prompts),
        data_sha256=digest(corpus),
        prompts_sha256=digest(prompts),
        stops=stop_ids(tokenizer),
        sacrebleu=version("sacrebleu"),
        **settings,
    )
    path = args.weights or args.snapshot
    report = dict(
        engine=args.engine,
        comparison=spec,
        environment=environment(),
        snapshot=snapshot,
        weights=artifacts(path) if path != args.snapshot else snapshot,
        peak_device_mib=None,
    )
    start = perf_counter()
    options = {}
    if args.engine == "eole":
        from eole import EOLE_COMPILE_MODE, EOLE_TORCH_COMPILE

        options = dict(flash=args.eole_flash, context_length=args.eole_context_length)
        report["environment"]["eole_inference"] = {
            "compile_enabled": EOLE_TORCH_COMPILE,
            "compile_mode": EOLE_COMPILE_MODE,
            **options,
        }
    engine = ENGINES[args.engine](path, tokenizer, args.limit, args.device, **options)
    try:
        report["initialization_seconds"] = perf_counter() - start
        with device_monitor(args.device, report) as sync:
            report["measurements"] = measure(
                engine.generate,
                prompts,
                lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                corpus,
                synchronize=sync,
                **settings,
            )
    finally:
        engine.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path, help="Local HF directory used for prompts")
    parser.add_argument("--weights", type=Path, help="Converted engine checkpoint")
    parser.add_argument("--engine", choices=ENGINES, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=256, help="Maximum new tokens")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokenize", help="SacreBLEU tokenizer override")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eole-flash", action="store_true", help="Use FlashAttention and fused Eole projections")
    parser.add_argument("--eole-context-length", type=int, default=4096, help="Eole KV-cache context length")
    args = parser.parse_args()
    if (args.engine in {"eole", "ct2"}) != bool(args.weights):
        parser.error("Supply --weights for Eole and CT2 only")
    if args.eole_flash and (args.engine != "eole" or args.device == "cpu"):
        parser.error("--eole-flash requires Eole on CUDA")
    if args.eole_context_length != 4096 and (args.engine != "eole" or not 1 <= args.eole_context_length <= 4096):
        parser.error("--eole-context-length requires Eole and a length from 1 to 4096")
    if args.output.exists():
        parser.error("Use a new report file")
    report = benchmark(args)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
