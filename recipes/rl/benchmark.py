"""Measure full GRPO updates in a fresh process for each device placement."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import yaml
from tokenizers import Tokenizer

from eole.config.run import TrainConfig
from eole.training.worker import configure_process, prepare_trainer
from eole.training.statistics import Statistics


def run(args, output):
    raw = yaml.safe_load(os.path.expandvars(Path(__file__).with_name("grpo.yaml").read_text()))
    mode = args.mode
    raw["training"].update(
        model_path=output,
        rl_reward_metric="CHRF",
        rl_gen_max_length=32,
        rl_rollout_batch_size=1 if mode == "serial" else 4,
        rl_reference_device=1 if mode in ("reference", "both") else None,
        rl_rollout_device=1 if mode in ("generation", "both") else None,
        rl_updates_per_group=1,
    )
    config = TrainConfig(**raw)
    configure_process(config, 0)
    _, trainer = prepare_trainer(config, 0)
    tok = Tokenizer.from_file("tokenizer.json")
    batches = []
    for row in Path(__file__).with_name("math.jsonl").read_text().splitlines():
        user, answer = json.loads(row)["messages"]

        def encode(t):
            return tok.encode(t, add_special_tokens=False).ids

        prompt = encode("user: " + user["content"] + "\n") + encode("assistant:")
        gold = encode(answer["content"]) + [2]
        batches.append(
            dict(
                src=torch.tensor([(prompt + gold)[:-1]], device="cuda"),
                tgt=torch.tensor([[0] * (len(prompt) - 1) + gold], device="cuda"),
            )
        )
    devices = [0] if mode in ("serial", "local") else [0, 1]

    def sync():
        for d in devices:
            torch.cuda.synchronize(d)

    times = dict(generate=0.0, copy=0.0)

    def measure(obj, method, key):
        fn = getattr(obj, method)

        def timed(*a, **kw):
            sync()
            start = perf_counter()
            result = fn(*a, **kw)
            sync()
            times[key] += perf_counter() - start
            return result

        setattr(obj, method, timed)

    measure(trainer, "_generate", "generate")
    if trainer.replica is not None:
        measure(trainer.replica, "load_state_dict", "copy")
    torch.manual_seed(42)
    tokens = 0
    flat = []
    for step in range(args.steps + 1):
        if step == 1:
            sync()
            for d in devices:
                torch.cuda.reset_peak_memory_stats(d)
            times.update(generate=0.0, copy=0.0)
            start = perf_counter()
        trainer.samples = None
        stats = Statistics()
        trainer._train_step(batches, 1, stats, Statistics())
        if step == 0 and any(p.grad is None for p in trainer.model.decoder.parameters() if p.requires_grad):
            raise RuntimeError("Missing decoder gradients")
        if step:
            tokens += stats.n_tokens
            flat.append(stats.computed_metrics["flat_groups"])
    sync()
    elapsed = perf_counter() - start
    print(
        json.dumps(
            dict(
                mode=mode,
                devices=[torch.cuda.get_device_name(d) for d in devices],
                peak_gib=[torch.cuda.max_memory_allocated(d) / 2**30 for d in devices],
                tokens=tokens,
                seconds=elapsed,
                steps=args.steps,
                updates_s=args.steps / elapsed,
                rollout_tokens_s=tokens / times["generate"],
                copy_ms=1000 * times["copy"] / args.steps,
                flat=flat,
            )
        )
    )
    trainer.report_manager.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["serial", "local", "reference", "generation", "both"])
    parser.add_argument("--steps", type=int, default=5)
    with TemporaryDirectory() as output:
        run(parser.parse_args(), output)
