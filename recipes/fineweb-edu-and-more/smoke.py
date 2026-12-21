"""Run two GPU updates on local text and check the saved Gemma scales."""

import argparse
import tempfile
from pathlib import Path

import torch
import yaml
from safetensors import safe_open

from eole import TrainingPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-length", action="store_true", help="Use the configured token budget and accumulation")
    args = parser.parse_args()
    config = yaml.safe_load(Path("pretrain.yaml").read_text())
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        root = Path(tmp)
        corpus = root / "train.txt"
        if args.full_length:
            length = config["transforms_configs"]["huggingface_tokenize"]["max_length"]
            corpus.write_text("".join(f"{i} " + "The moon orbits Earth. " * (length // 4) + "\n" for i in range(64)))
        else:
            corpus.write_text(
                "A small training example about the moon and the solar system.\nThe capital of France is Paris.\n" * 32
            )
            config["training"].update(batch_size=128, accum_count=[1])
        config.update(data={"train": {"path_src": str(corpus), "weight": 1}}, tensorboard=False, report_every=1)
        config["training"].update(
            model_path=str(root / "model"),
            save_checkpoint_steps=2,
            num_workers=0,
            bucket_size=32,
            bucket_size_init=32,
            bucket_size_increment=0,
            warmup_steps=1,
        )
        result = TrainingPipeline(config).train(train_steps=2)
        print(f"Peak CUDA memory allocated by PyTorch: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        if result.step != 2 or result.checkpoint is None:
            raise RuntimeError("Training did not produce the expected step 2 checkpoint")
        with safe_open(str(Path(result.checkpoint) / "model.00.safetensors"), framework="pt") as f:
            names = [
                name
                for name in f.keys()
                if name.endswith(("input_layernorm.weight", "post_attention_layernorm.weight"))
            ]
            if len(names) != 32:
                raise RuntimeError(f"Expected two residual norms per layer, found {len(names)} in total")
            for name in names:
                weight = f.get_tensor(name)
                if not torch.isfinite(weight).all() or not weight.count_nonzero():
                    raise RuntimeError(f"Invalid or unchanged scale in {name}")
        print("Two updates completed and all 32 residual RMSNorm weights are finite and nonzero.")


if __name__ == "__main__":
    main()
