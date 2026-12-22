"""Train a byte-level BPE on the pretraining mixture and export Eole IDs."""

import itertools
from pathlib import Path

import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def streams(config):
    from datasets import load_dataset
    from pyarrow.dataset import ParquetFragmentScanOptions

    for name, spec in config["data"].items():
        if name == "valid":
            continue
        parts = spec["path_src"].removeprefix("hf://").split("/")
        dataset = load_dataset(
            "/".join(parts[:2]),
            *parts[2:-1],
            streaming=True,
            split="train",
            fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False)
        )
        yield dataset, parts[-1], spec["weight"]


def sample(config):
    for dataset, field, weight in streams(config):
        print("Sampling", dataset.info.dataset_name, flush=True)
        for row in itertools.islice(dataset, weight * 2048):
            yield row[field][:4096]


def build_vocab_tokens(vocab, size):
    if len(vocab) != size or set(vocab.values()) != set(range(size)):
        raise ValueError("Expected contiguous tokenizer IDs matching the configured vocabulary size")
    return sorted(vocab, key=vocab.get)


def main():
    config = yaml.safe_load(Path("pretrain.yaml").read_text())
    size = config["src_vocab_size"]
    special = [config[key + "_token"] for key in ("pad", "unk", "eos", "bos")]
    path = Path("tokenizer.json")
    if path.exists():
        tokenizer = Tokenizer.from_file(str(path))
    else:
        tokenizer = Tokenizer(models.BPE(unk_token=config["unk_token"]))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=size,
            min_frequency=2,
            special_tokens=special,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
            max_token_length=64,
        )
        tokenizer.train_from_iterator(sample(config), trainer)
    tokens = build_vocab_tokens(tokenizer.get_vocab(), size)
    if tokens[:4] != special or not set(pre_tokenizers.ByteLevel.alphabet()).issubset(tokens):
        raise ValueError("Incompatible special tokens or byte alphabet")
    if not path.exists():
        tokenizer.save(str(path))
    Path("vocab.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")
    print("Exported", len(tokens), "tokens")


if __name__ == "__main__":
    main()
