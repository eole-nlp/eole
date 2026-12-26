"""Small CPU decoder recipe shared by recovery tests."""

from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers

from eole import TrainingPipeline


def recipe(root, name, output):
    recipes = Path(__file__).resolve().parents[1] / "recipes"
    cfg = yaml.safe_load((recipes / ("fineweb-edu-and-more" if name == "sft" else "rl") / f"{name}.yaml").read_text())
    cfg["src_vocab"] = str(root / "vocab.txt")
    cfg["transforms_configs"]["sft_tokenize"]["path"] = str(root / "tokenizer.json")
    for data in cfg["data"].values():
        data["path_src"] = str(root / f"{name}.jsonl")
    cfg["training"].update(
        compute_dtype="fp32",
        gpu_ranks=[],
        model_path=str(root / output),
        valid_steps=1,
        train_steps=4,
        save_checkpoint_steps=1,
        accum_count=[1],
    )
    if name == "sft":
        cfg["training"].pop("train_from")
        cfg["model"] = dict(
            architecture="transformer_lm",
            layers=1,
            hidden_size=32,
            heads=2,
            transformer_ff=64,
            max_position_embeddings=128,
            embeddings=dict(word_vec_size=32, position_encoding_type="Rotary"),
            decoder=dict(decoder_type="transformer"),
        )
    else:
        cfg["training"].update(train_from=str(root / "base/step_1"), rl_reference_model=str(root / "base/step_1"))
    return cfg


def tokenizer(root):
    tokens = [
        "<|pad|>",
        "<|bos|>",
        "<|endoftext|>",
        "<|unk|>",
        "user",
        "assistant",
        ":",
        "q",
        "yes",
        "no",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
    ]
    tok = Tokenizer(models.WordLevel({v: i for i, v in enumerate(tokens)}, unk_token=tokens[3]))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(root / "tokenizer.json"))
    (root / "vocab.txt").write_text("\n".join(tokens) + "\n")
    return tokens


def base_model(root):
    tokenizer(root)
    (root / "sft.jsonl").write_text(
        '{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"yes"}]}\n' * 2
    )
    TrainingPipeline(recipe(root, "sft", "base")).train(train_steps=1)


def assert_same_checkpoint(first, second):
    for load, name in [(load_file, "model.00.safetensors"), (torch.load, "optimizer.pt")]:
        torch.testing.assert_close(load(first / name), load(second / name), atol=0, rtol=0)
