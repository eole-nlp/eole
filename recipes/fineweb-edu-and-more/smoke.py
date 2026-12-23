"""Check local pretraining and resume, or run a short streamed training and validation trial."""

import argparse
import math
import tempfile
from pathlib import Path

import torch
import yaml
from safetensors import safe_open

from eole import TrainingPipeline


def stream_trial(config):
    from eole.config.run import TrainConfig
    from eole.training.worker import train_worker
    from packed_validation import validation_sets
    from train import PackedStream

    config["training"].update(
        train_steps=20,
        save_checkpoint_steps=10,
        valid_steps=20,
        warmup_steps=2,
        accum_count=[1],
        bucket_size_init=64,
        bucket_size=128,
        bucket_size_increment=64,
    )
    progress = []
    sets = validation_sets(config)
    stream = PackedStream(config)
    size = config["training"]["batch_size"]
    length = config["transforms_configs"]["huggingface_tokenize"]["max_length"]
    try:
        result = train_worker(
            TrainConfig(**config),
            0,
            on_progress=progress.append,
            train_iter=stream.batches(length, 20 * size, size, size),
            valid_iter=sets,
        )
    finally:
        for rows, _, _ in stream.rows:
            rows.close()
    if result.step != 20 or result.checkpoint is None or not progress:
        raise RuntimeError("Expected 20 updates and a checkpoint")
    ppl = progress[-1].validation_perplexity
    if ppl is None or not math.isfinite(ppl):
        raise RuntimeError(f"Expected finite held-out mixture perplexity, got {ppl}")
    print(f"Streamed 20 updates. held-out mixture perplexity: {ppl:.2f}")


def residual_scales(checkpoint):
    with safe_open(str(checkpoint / "model.00.safetensors"), framework="pt") as f:
        scales = {
            name: f.get_tensor(name).clone()
            for name in f.keys()
            if name.endswith(("input_layernorm.weight", "post_attention_layernorm.weight"))
        }
    if len(scales) != 40:
        raise RuntimeError(f"Expected two residual norms per layer, found {len(scales)} in total")
    for name, weight in scales.items():
        if not torch.isfinite(weight).all() or not weight.count_nonzero():
            raise RuntimeError(f"Invalid or unchanged scale in {name}")
    return scales


def local_trial(config, corpus, full_length):
    if full_length:
        length = config["transforms_configs"]["huggingface_tokenize"]["max_length"]
        corpus.write_text("".join(f"{i} " + "The moon orbits Earth. " * (length // 4) + "\n" for i in range(64)))
    else:
        corpus.write_text(
            "A small training example about the moon and the solar system.\nThe capital of France is Paris.\n" * 32
        )
        config["training"].update(batch_size=128, accum_count=[1])
    config["data"] = {"train": {"path_src": str(corpus), "weight": 1}}
    config["training"].update(
        save_checkpoint_steps=2, bucket_size=32, bucket_size_init=32, bucket_size_increment=0, warmup_steps=5
    )
    pipeline = TrainingPipeline(config)
    first = pipeline.train(train_steps=2)
    if first.step != 2 or first.checkpoint is None:
        raise RuntimeError("Expected a step 2 checkpoint")
    before = residual_scales(first.checkpoint)
    steps = []
    result = pipeline.resume(first.checkpoint, train_steps=4, on_progress=lambda event: steps.append(event.step))
    if steps != [3, 4] or result.step != 4 or result.checkpoint is None:
        raise RuntimeError(f"Expected resumed steps 3 and 4 and a final checkpoint, got {steps}")
    after = residual_scales(result.checkpoint)
    if all(torch.equal(before[name], after[name]) for name in before):
        raise RuntimeError("No residual scales changed after resuming")
    print("Resumed at step 3, completed step 4 and verified all 40 residual RMSNorm weights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stream", action="store_true", help="Run 20 updates on the real mix and score all packed sets")
    mode.add_argument("--full-length", action="store_true", help="Use the configured token budget and accumulation")
    args = parser.parse_args()
    config = yaml.safe_load(Path("pretrain.yaml").read_text())
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        config.update(tensorboard=False, report_every=1)
        config["training"]["model_path"] = str(Path(tmp) / "model")
        if args.stream:
            stream_trial(config)
        else:
            local_trial(config, Path(tmp) / "train.txt", args.full_length)
        print(f"Peak CUDA memory allocated by PyTorch: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
