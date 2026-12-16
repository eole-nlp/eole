"""Experimental, process-local FP32 CPU projection benchmarks for Gemma 3 1B."""

import argparse
import ctypes
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from benchmarks.genai.run import SHORT_PROMPTS, measure
from benchmarks.translation.engines import CTranslate2Translator
from benchmarks.translation.run import environment
from recipes.translategemma.translate import EoleTranslator


def sgemm(library):
    """Use oneDNN's row-major FP32 GEMM for X @ W.T, without repacking W."""
    fn = ctypes.CDLL(str(library.resolve(strict=True))).dnnl_sgemm
    dim, scalar, ptr = ctypes.c_int64, ctypes.c_float, ctypes.c_void_p
    fn.argtypes = [ctypes.c_char, ctypes.c_char, dim, dim, dim, scalar, ptr, dim, ptr, dim, scalar, ptr, dim]
    fn.restype = ctypes.c_int

    def project(x, weight):
        if any(t.device.type != "cpu" or t.dtype != torch.float32 or not t.is_contiguous() for t in (x, weight)):
            raise ValueError("Expected contiguous CPU FP32 inputs")
        m, k = x.shape
        n, width = weight.shape
        if width != k or min(m, n, k) < 1:
            raise ValueError("Incompatible projection dimensions")
        out = x.new_empty(m, n)
        status = fn(b"N", b"T", m, n, k, 1, x.data_ptr(), k, weight.data_ptr(), k, 0, out.data_ptr(), n)
        if status:
            raise RuntimeError(f"oneDNN SGEMM failed with status {status}")
        return out

    return project


def projection(weight, kind, gemm):
    """Prepare weights once. Preserve all leading dimensions of the input."""
    weight = weight.detach().contiguous()
    if kind == "packed":
        packed = torch.ops.mkldnn._reorder_linear_weight(weight, 1)
    elif kind == "mkldnn":
        packed = weight.to_mkldnn()
    elif kind != "sgemm" or gemm is None:
        raise ValueError("Unknown or unavailable projection")

    def forward(x):
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        if kind == "packed":
            y = torch.ops.mkldnn._linear_pointwise(rows, packed, None, "none", [], None)
        elif kind == "mkldnn":
            y = torch._C._nn.mkldnn_linear(rows.to_mkldnn(), packed, None).to_dense()
        else:
            y = gemm(rows, weight)
        return y.view(*x.shape[:-1], weight.shape[0])

    return forward


def configure(model, gemm, kind, scope, fused):
    if fused:
        for layer in model.decoder.transformer_layers:
            layer.self_attn._fuse_KVQ()
            layer.mlp._fuse_gate()
    count = 0
    if kind != "native":
        for layer in model.modules():
            if type(layer) is not torch.nn.Linear:
                continue
            if scope == "head" and layer is not model.generator:
                continue
            if scope == "decoder" and layer is model.generator:
                continue
            if layer.bias is not None:
                raise ValueError("This benchmark requires bias-free projections")
            layer.forward = projection(layer.weight, kind, gemm)
            count += 1
        if not count:
            raise ValueError("No matching linear layers")
    return count


def prompt_ids(tokenizer, text):
    rendered = tokenizer.apply_chat_template(
        [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def profile(engine, rows, args, tokenizer):
    runs = measure(engine.generate, rows, 1, args.limit, lambda: None, args.repeats, tokenizer.pad_token_id)
    rates = [sum(map(len, r["ids"])) / sum(r["seconds"]) for r in runs]
    return dict(runs=runs, tokens_per_second=median(rates))


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dnnl", type=Path, help="Optional trusted oneDNN shared library")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--all-prompts", action="store_true")
    parser.add_argument("--variants", nargs="+", help="Run selected variants only")
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.limit <= 256 or args.repeats < 1:
        parser.error("Use a fresh output directory, 1–256 tokens and positive repeats")
    gemm = sgemm(args.dnnl) if args.dnnl else None
    variants = {"ct2": None, "native": ("native", "all", False), "fused": ("native", "all", True)}
    for kind in ("mkldnn", "packed", "sgemm"):
        if kind == "sgemm" and not gemm:
            continue
        variants[kind] = (kind, "all", False)
    if gemm:
        variants.update(
            head=("sgemm", "head", False), decoder=("sgemm", "decoder", False), fused_sgemm=("sgemm", "all", True)
        )
    selected = args.variants or list(variants)
    if not set(selected) <= variants.keys() or len(set(selected)) != len(selected):
        parser.error(f"Select distinct variants from {list(variants)}")
    args.output.mkdir()
    tokenizer = AutoTokenizer.from_pretrained(args.models / "hf")
    prompts = SHORT_PROMPTS if args.all_prompts else SHORT_PROMPTS[:1]
    rows = [prompt_ids(tokenizer, text) for text in prompts]
    for name in selected:
        start = perf_counter()
        if name == "ct2":
            engine = CTranslate2Translator(args.models / "ct2", tokenizer, args.limit, "cpu")
        else:
            engine = EoleTranslator(args.models / "eole", tokenizer, args.limit, "cpu")
        try:
            count = 0
            if name != "ct2":
                count = configure(engine.engine.predictor.model, gemm, *variants[name])
            setup = perf_counter() - start
            result = profile(engine, rows, args, tokenizer)
            result.update(
                variant=name,
                prompt_ids=rows,
                limit=args.limit,
                setup_seconds=setup,
                replaced=count,
                threads=torch.get_num_threads(),
                environment=environment(),
                library=args.dnnl.name if args.dnnl else None,
            )
            (args.output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
            print(f"{name}: {result['tokens_per_second']:.2f} tok/s ({count} replaced)", flush=True)
        finally:
            engine.close()
            del engine
            gc.collect()


if __name__ == "__main__":
    main()
