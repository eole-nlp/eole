"""Export an Eole base model with merged or trainable LoRA weights."""

import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from eole.bin import BaseBin
from eole.config import recursive_model_fields_set
from eole.models.model_saver import get_metadata
from eole.utils.logging import init_logger, logger


def _copy_tokenizers(config, output):
    """Relocate local tokenizer files expanded by get_metadata."""
    if config.get("src_vocab"):
        vocab = Path(config["src_vocab"])
        if vocab.name == "vocab.txt" and vocab.is_file():
            shutil.copyfile(vocab, output / "vocab.txt")
            config["src_vocab"] = "${MODEL_PATH}/vocab.txt"

    copied = {}
    for settings in config.get("transforms_configs", {}).values():
        for field in ("path", "src_subword_model", "tgt_subword_model", "src_subword_vocab", "tgt_subword_vocab"):
            if not settings.get(field):
                continue
            source = Path(settings[field]).absolute()
            if source not in copied:
                target = (
                    output / "tokenizer.json"
                    if source.name == "tokenizer.json"
                    else output / "tokenizers" / source.name
                )
                if target.exists():
                    target = output / "tokenizers" / str(len(copied)) / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                if source.name == "tokenizer.json":
                    alignment = source.parent / "alignment_tokenizer" / "tokenizer.json"
                    if alignment.is_file():
                        folder = target.parent / "alignment_tokenizer"
                        folder.mkdir()
                        shutil.copyfile(alignment, folder / "tokenizer.json")
                copied[source] = "${MODEL_PATH}/" + target.relative_to(output).as_posix()
            settings[field] = copied[source]


def _export_weights(base, adapter, training, merge, output):
    shards = sorted(base.glob("model.*.safetensors"))
    if not shards:
        raise ValueError(f"No base model shards in {base}")
    keys = set(adapter.keys())
    modules = {key.rsplit(".", 1)[0] for key in keys if key.endswith((".lora_A", ".lora_B"))}
    if not modules or training.lora_rank <= 0:
        raise ValueError("Expected LoRA factors and a positive lora_rank")
    factors = {module + suffix for module in modules for suffix in (".lora_A", ".lora_B")}
    if factors - keys:
        raise ValueError(f"Missing LoRA factors: {sorted(factors - keys)}")
    replacements = keys - factors
    unexpected = {key for key in replacements if "estimator" not in key and not key.endswith(".bias")}
    if unexpected:
        raise ValueError(f"Unexpected adapter parameters: {sorted(unexpected)}")
    pending = {module + ".weight" for module in modules}
    scale = training.lora_alpha / training.lora_rank

    for index, shard in enumerate(shards):
        weights = load_file(shard, device="cpu")
        # Replace trained biases in their original shard, even when the
        # corresponding projection was saved in a different shard.
        for key in replacements.intersection(weights):
            value = adapter.get_tensor(key)
            if value.shape != weights[key].shape:
                raise ValueError(f"Adapter shape mismatch for {key}")
            weights[key] = value
            replacements.remove(key)

        for key in pending.intersection(weights):
            module = key.removesuffix(".weight")
            a = adapter.get_tensor(module + ".lora_A")
            b = adapter.get_tensor(module + ".lora_B")
            weight = weights[key]
            if a.ndim != 2 or b.ndim != 2 or a.size(0) != training.lora_rank or b.size(1) != training.lora_rank:
                raise ValueError(f"Invalid LoRA rank for {module}")
            # Square tables require the module name to determine orientation.
            embedding = module.rsplit(".", 1)[-1] in {
                "embeddings",
                "position_embeddings",
                "token_type_embeddings",
                "relative_positions_embeddings",
                "pe",
                "relative_attention_bias",
                "embed_positions",
                "pos_embed",
                "class_embedding",
                "predecessor_codebook",
                "successor_codebook",
            }
            shape = (a.size(1), b.size(0)) if embedding else (b.size(0), a.size(1))
            if weight.shape != shape:
                raise ValueError(f"LoRA shape mismatch for {key}")
            if merge:
                delta = b @ a
                weight.add_((delta.T if embedding else delta) * scale)
                del delta
            else:
                weights[module + ".lora_A"] = a
                weights[module + ".lora_B"] = b
            pending.remove(key)

        if index == len(shards) - 1:
            # A fine-tuned estimator can be absent from the base checkpoint.
            unmatched = pending | {key for key in replacements if "estimator" not in key}
            if unmatched:
                raise ValueError(f"Unmatched adapter parameters: {sorted(unmatched)}")
            for key in replacements:
                weights[key] = adapter.get_tensor(key)
        logger.info("Exporting %s", shard.name)
        save_file(weights, output / f"model.{index:02d}.safetensors")
        del weights


class LoraWeights(BaseBin):
    @classmethod
    def add_args(cls, parser):
        parser.add_argument(
            "--action",
            type=str,
            required=False,
            default="merge",
            choices=["merge", "concat"],
            help="Fold LoRA into base weights or retain separate factors for training",
        )
        parser.add_argument("--base_model", type=str, required=True, help="Path to the base model")
        parser.add_argument(
            "--lora_weights",
            type=str,
            required=True,
            help="Path to the LoRA checkpoint",
        )
        parser.add_argument("--output", type=str, required=True, help="New or empty output directory")

    @classmethod
    def run(cls, args):
        init_logger()
        base = Path(args.base_model)
        destination = Path(args.output)
        if destination.is_symlink():
            raise ValueError(f"Output directory cannot be a symlink: {destination}")
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise ValueError(f"Expected a new or empty output directory: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = get_metadata(str(args.lora_weights))
        config = checkpoint["config"]
        config.training.quant_layers = []
        config.training.parallel_mode = "data_parallel"
        merge = args.action == "merge"
        if merge:
            config.training.lora_layers = []
            config.training.lora_embedding = False
            config.training.update_vocab = False
            config.training.train_from = None
            config.training.quant_type = ""
        metadata = recursive_model_fields_set(config)
        inference = json.loads((base / "config.json").read_text(encoding="utf-8")).get("inference")
        if inference is not None:
            metadata["inference"] = inference

        # A late failure must not publish a partial checkpoint.
        with TemporaryDirectory(dir=destination.parent) as tmp:
            output = Path(tmp) / "checkpoint"
            output.mkdir()
            _copy_tokenizers(metadata, output)
            with safe_open(Path(args.lora_weights) / "model.00.safetensors", framework="pt", device="cpu") as adapter:
                _export_weights(base, adapter, config.training, merge, output)
            if not merge:
                torch.save(checkpoint["optim"], output / "optimizer.pt")
            for name, data in (("vocab", checkpoint["vocab"]), ("config", metadata)):
                (output / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            # Windows cannot rename over an existing empty directory.
            if os.name == "nt" and destination.exists():
                destination.rmdir()
            output.rename(destination)
