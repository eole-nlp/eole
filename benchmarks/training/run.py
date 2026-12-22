"""Measure fixed-workload hybrid LM training on one host with one or more GPUs."""

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
import yaml
from tokenizers import Tokenizer

from eole.config.run import TrainConfig
from eole.training.launcher import validate_training
from eole.training.worker import train_worker

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "recipes/fineweb-edu-and-more"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_tokens(path, tokenizer, eos, pad):
    """Treat nonempty lines as documents. Never count padding as a target."""
    ids = []
    tokenizer.encode_special_tokens = True
    tokenizer.no_padding()
    tokenizer.no_truncation()
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                ids.extend(tokenizer.encode(line.rstrip("\n"), add_special_tokens=False).ids)
                ids.append(eos)
    if not ids or pad in ids:
        raise ValueError("Expected nonempty training data without padding IDs")
    return np.asarray(ids, dtype=np.int64)


def windows(ids, step, rows, length, rank, world):
    """Partition a single global update. Neighbouring windows share one boundary token."""
    if rows % world or not 0 <= rank < world:
        raise ValueError("Global sequences must divide evenly between ranks")
    local = rows // world
    start = (step * rows + rank * local) * length
    block = np.take(ids, np.arange(start, start + local * length + 1), mode="wrap")
    return block[:-1].reshape(local, length), block[1:].reshape(local, length)


def summarize(ranks, tokens):
    # All ranks start the timed span together. Count the global targets only once.
    steps = len(ranks[0]["updates_s"])
    if not steps or any(len(r["updates_s"]) != steps or len(r["input_s"]) != steps for r in ranks):
        raise ValueError("Incomplete rank measurements")
    elapsed = max(sum(r["updates_s"]) for r in ranks)
    return dict(
        measured_targets=tokens * steps,
        targets_per_second=tokens * steps / elapsed,
        mean_update_s=elapsed / steps,
        mean_input_s=max(statistics.mean(r["input_s"]) for r in ranks),
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in ranks),
        peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in ranks),
        median_update_s=statistics.median(max(v) for v in zip(*(r["updates_s"] for r in ranks))),
        save_s=max(r["save_s"] for r in ranks),
        resume_s=max(r["resume_s"] for r in ranks),
    )


def measure(args, rank, world, directory):
    raw = yaml.safe_load((RECIPE / "pretrain.yaml").read_text())
    tok_path, vocab = args.assets / "tokenizer.json", args.assets / "vocab.txt"
    start = perf_counter()
    tokenizer = Tokenizer.from_file(str(tok_path))
    tokens = vocab.read_text(encoding="utf-8").splitlines()
    if len(tokens) != raw["src_vocab_size"] or tokenizer.get_vocab() != {t: i for i, t in enumerate(tokens)}:
        raise ValueError("Expected the recipe tokenizer and its matching vocabulary")
    eos, pad = (tokenizer.token_to_id(raw[k]) for k in ("eos_token", "pad_token"))
    if eos is None or pad is None or eos == pad:
        raise ValueError("Expected distinct EOS and padding IDs")
    ids = read_tokens(args.train, tokenizer, eos, pad)
    prepare_s = perf_counter() - start
    last = args.warmup + args.steps
    tokens = args.sequences * args.length
    raw.update(
        src_vocab=str(vocab),
        tensorboard=False,
        report_every=last + 2,
        data=dict(train=dict(path_src=str(args.train), weight=1), valid=dict(path_src=str(args.valid))),
    )
    raw["transforms_configs"]["huggingface_tokenize"].update(path=str(tok_path), max_length=args.length)
    raw["training"].update(
        model_path=str(directory),
        world_size=world,
        gpu_ranks=list(range(world)),
        parallel_mode="data_parallel",
        batch_size=args.microbatch * args.length,
        accum_count=[math.ceil((args.sequences // world) / args.microbatch)],
        train_steps=last + 1,
        warmup_steps=args.warmup,
        valid_steps=[args.warmup, last + 1],
        save_checkpoint_steps=0,
        keep_checkpoint=1,
    )
    stats = dict(gpu=torch.cuda.get_device_name(), prepare_s=prepare_s, updates_s=[], input_s=[], validation=[])
    device = torch.device("cuda", rank)

    def sync():
        torch.cuda.synchronize(device)
        if world > 1:
            dist.barrier()

    def phase(first, stop, checkpoint=None):
        config = TrainConfig(**raw)
        if checkpoint:
            config.training.train_from = str(checkpoint)
            config.training.keep_checkpoint = 0
        validate_training(config)
        sync()
        launch = perf_counter()
        tick = None
        completed = first

        def batches():
            if checkpoint:
                sync()
                stats["resume_s"] = perf_counter() - launch
            for step in range(first, stop):
                if completed != step:
                    raise RuntimeError("Optimizer skipped an update, reduce the microbatch size")
                begin = perf_counter()
                src, tgt = windows(ids, step, args.sequences, args.length, rank, world)
                x, y = (torch.as_tensor(a, device=device) for a in (src, tgt))
                lengths = torch.full((len(src),), args.length, dtype=torch.long, device=device)
                torch.cuda.synchronize(device)
                if args.warmup <= step < last:
                    stats["input_s"].append(perf_counter() - begin)
                for i in range(0, len(src), args.microbatch):
                    sl = slice(i, i + args.microbatch)
                    size = len(x[sl])
                    yield dict(
                        src=x[sl],
                        tgt=y[sl],
                        srclen=lengths[sl],
                        images=None,
                        prefix_len=None,
                        cid=["bench"] * size,
                        cid_line_number=list(range(i, i + size)),
                    ), 0

        def progress(event):
            nonlocal tick, completed
            completed += 1
            if event.step != completed:
                raise RuntimeError("Unexpected optimizer step")
            if event.validation_perplexity is not None:
                stats["validation"].append(dict(targets=completed * tokens, loss=math.log(event.validation_perplexity)))
            if completed == args.warmup:
                sync()
                torch.cuda.reset_peak_memory_stats(device)
                tick = perf_counter()
            elif args.warmup < completed <= last:
                torch.cuda.synchronize(device)
                now = perf_counter()
                stats["updates_s"].append(now - tick)
                tick = now
                if completed == last:
                    stats.update(
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    )

        result = train_worker(config, rank, on_progress=progress, train_iter=batches())
        sync()
        if result.step != stop or completed != stop:
            raise RuntimeError("Incomplete benchmark, check for skipped updates")
        if not checkpoint:
            stats["save_s"] = perf_counter() - tick
            if result.checkpoint is None:
                raise RuntimeError("Missing benchmark checkpoint")
            return result.checkpoint

    checkpoint = phase(0, last)
    gc.collect()
    torch.cuda.empty_cache()
    phase(last, last + 1, checkpoint)
    if rank == 0 and len(stats["validation"]) != 2:
        raise RuntimeError("Expected validation before timing and after resume")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=RECIPE)
    parser.add_argument("--train", type=Path, default=ROOT / "tests/data/src-train.txt")
    parser.add_argument("--valid", type=Path, default=ROOT / "tests/data/src-val.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--sequences", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if min(args.length, args.sequences, args.microbatch, args.warmup, args.steps) < 1 or args.sequences % world:
        parser.error("Use positive sizes and a multiple of world size for --sequences")
    if int(os.environ.get("LOCAL_WORLD_SIZE", world)) != world or world > torch.cuda.device_count():
        parser.error("Use one host and one process per visible CUDA device")
    if args.microbatch > args.sequences // world:
        parser.error("Microbatch exceeds the number of sequences per rank")
    if args.output.exists():
        parser.error("Choose a new report path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            shared = [str(Path(tmp).resolve())]
            if world > 1:
                dist.broadcast_object_list(shared, src=0)
            local = measure(args, rank, world, Path(shared[0]))
            ranks = [local] * world
            if world > 1:
                dist.all_gather_object(ranks, local)
            if rank == 0:
                write_report(args, ranks)
    finally:
        if world > 1:
            dist.destroy_process_group()


def compare(report, baseline):
    keys = ("workload", "microbatch", "torch", "cuda", "packages", "benchmark_sha256")
    if len(baseline["ranks"]) != 1 or any(baseline[key] != report[key] for key in keys):
        raise ValueError("Expected a single-GPU baseline for this workload, microbatch and software stack")
    summary = report["summary"]
    summary["speedup"] = summary["targets_per_second"] / baseline["summary"]["targets_per_second"]
    summary["efficiency"] = summary["speedup"] / len(report["ranks"])


def write_report(args, ranks):
    workload = dict(
        length=args.length,
        sequences=args.sequences,
        steps=args.steps,
        warmup=args.warmup,
        train=digest(args.train),
        valid=digest(args.valid),
        tokenizer=digest(args.assets / "tokenizer.json"),
        recipe=digest(RECIPE / "pretrain.yaml"),
    )
    summary = summarize(ranks, args.length * args.sequences)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    report = dict(
        revision=revision.stdout.strip() or None,
        packages={name: version(name) for name in ("tokenizers", "triton", "fla-core", "torch-optimi")},
        benchmark_sha256=digest(Path(__file__)),
        workload=workload,
        microbatch=args.microbatch,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        ranks=ranks,
        summary=summary,
    )
    if args.baseline:
        compare(report, json.loads(args.baseline.read_text()))
    payload = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x") as f:
        f.write(payload + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
