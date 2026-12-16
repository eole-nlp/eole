"""Measure one resident Gemma 3 1B IT engine on the four original prompts."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from benchmarks.translation.measure import digest, timed
from benchmarks.translation.run import ENGINES, artifacts, device_monitor, environment
from recipes.translategemma.translate import HFTranslator, stop_ids

SHORT_PROMPTS = (
    "Generate a 200 word text talking about George Orwell.",
    "What is the meaning of life?",
    "Who is Elon Musk?",
    "What is beyond the milky way?",
)


ESSAYS = tuple(
    f"Generate a 500-word text about {topic}."
    for topic in ("George Orwell", "the history of the printing press", "Elon Musk", "what lies beyond the Milky Way")
)
CONTEXT = 4096


def workload(profile, limit):
    questions, default = {"short": (SHORT_PROMPTS, 64), "essays": (ESSAYS, 1536)}[profile]
    return questions, default if limit is None else limit


class CausalHF(HFTranslator):
    """Gemma 3 1B uses a text-only checkpoint. Reuse the SDPA greedy generation path."""

    def __init__(self, path, tokenizer, limit, device):
        import torch
        from transformers import AutoModelForCausalLM

        self.device = device
        self.limit = limit
        self.pad = tokenizer.pad_token_id
        self.stops = stop_ids(tokenizer)
        self.model = (
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
            .eval()
            .to(device)
        )

    def generate(self, rows):
        return super().generate(rows, cache_implementation="static", max_cache_len=CONTEXT, disable_compile=True)


def measure(generate, prompts, batch, limit, sync, repeats, pad):
    batches = [prompts[i : i + batch] for i in range(0, len(prompts), batch)]
    runs = []
    for index in range(repeats + 1):
        times, outputs = [], []
        for rows in batches:
            elapsed, ids = timed(generate, rows, sync)
            if any(pad in row or not 0 < len(row) <= limit for row in ids):
                raise ValueError("Padded, empty or overlong continuation")
            times.append(elapsed)
            outputs.extend(ids)
        if index:
            runs.append(dict(seconds=times, ids=outputs))
    return runs


def benchmark(args):
    from transformers import AutoTokenizer

    hf = args.models / "hf"
    tokenizer = AutoTokenizer.from_pretrained(hf)
    prompts = []
    questions, _ = workload(args.profile, args.limit)
    for text in questions:
        rendered = tokenizer.apply_chat_template(
            [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if (
            ids[0] != tokenizer.bos_token_id
            or ids.count(tokenizer.bos_token_id) != 1
            or len(ids) + args.limit > CONTEXT
        ):
            raise ValueError("Expected one leading BOS and at most 4096 total tokens")
        prompts.append(ids)
    path = args.models / args.engine if args.engine in ("ct2", "eole") else hf
    snapshot = artifacts(hf)
    spec = dict(
        snapshot=digest(snapshot),
        profile=args.profile,
        context=CONTEXT,
        prompts=prompts,
        stops=stop_ids(tokenizer),
        limit=args.limit,
        repeats=args.repeats,
        warmup_passes=1,
        threads=os.environ.get("OMP_NUM_THREADS"),
    )
    report = dict(
        engine=args.engine,
        batch=args.batch,
        comparison=spec,
        environment=environment(),
        snapshot=snapshot,
        weights=artifacts(path) if path != hf else snapshot,
        questions=questions,
    )
    options = {}
    if args.engine == "eole":
        from eole import __version__

        report["environment"]["eole_source_version"] = __version__
        options = dict(flash=args.device != "cpu", context_length=CONTEXT, cpu_backend=args.cpu_backend)
        report["environment"]["eole_options"] = dict(**options, mode=os.getenv("EOLE_COMPILE_MODE"))
    factory = CausalHF if args.engine == "transformers" else ENGINES[args.engine]
    start = perf_counter()
    engine = factory(path, tokenizer, args.limit, args.device, **options)
    try:
        report["init_seconds"] = perf_counter() - start
        with device_monitor(args.device, report) as sync:
            runs = measure(engine.generate, prompts, args.batch, args.limit, sync, args.repeats, tokenizer.pad_token_id)
        if args.engine == "transformers":
            actual = getattr(engine.model, "_previous_max_cache_length", None)
            report["environment"]["hf_static_cache_length"] = actual
            if actual is not None and actual != CONTEXT:
                raise RuntimeError(f"Unexpected HF static cache size: {actual}")
        report["runs"] = runs
        report["samples"] = [tokenizer.decode(row) for row in runs[0]["ids"]]
    finally:
        engine.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--engine", required=True, choices=ENGINES)
    parser.add_argument("--cpu-backend", choices=("native", "onednn"), default="native")
    parser.add_argument("--batch", required=True, choices=(1, 4), type=int)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--profile", choices=["short", "essays"], help="Default: essays on CUDA, short on CPU")
    parser.add_argument("--limit", type=int, help="Maximum new tokens (essays: 1536, short: 64)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.cpu_backend == "onednn" and (args.engine != "eole" or args.device != "cpu"):
        parser.error("--cpu-backend onednn requires Eole on CPU")
    args.profile = args.profile or ("short" if args.device == "cpu" else "essays")
    _, args.limit = workload(args.profile, args.limit)
    if args.device == "cpu" and (args.engine not in ("eole", "ct2") or args.batch != 1):
        parser.error("CPU profile requires ct2 or eole at batch 1")
    if min(args.limit, args.repeats) < 1 or args.output.exists():
        parser.error("Use positive limits and repeats and a new output file")
    report = benchmark(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
