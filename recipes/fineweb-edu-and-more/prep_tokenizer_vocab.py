"""Train a byte-level BPE on the pretraining mixture and export Eole IDs."""

import itertools
from pathlib import Path

import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# Pin the physical shard order used for partitioning and restored stream cursors.
REVISIONS = {
    "HuggingFaceFW/fineweb-edu": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    "mlfoundations/dclm-baseline-1.0-parquet": "817d6752765f6a41261085171dd546b104f60626",
    "HuggingFaceTB/smollm-corpus": "3ba9d605774198c5868892d7a8deda78031a781f",
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
}


def source(path):
    from datasets import load_dataset
    from pyarrow.dataset import ParquetFragmentScanOptions

    parts = path.removeprefix("hf://").split("/")
    repo = "/".join(parts[:2])
    dataset = load_dataset(
        repo,
        *parts[2:-1],
        revision=REVISIONS[repo],
        streaming=True,
        split="train",
        fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False),
    )
    return dataset, parts[-1]


def streams(config, *, held_out=False):
    for name, spec in config["data"].items():
        if name == "valid":
            continue
        dataset, field = source(spec["path_src"])
        if dataset.num_shards < 2:
            raise ValueError(f"{name} needs at least two shards for disjoint validation")
        # Contiguous partitioning keeps the original training prefix and cursor order.
        split = dataset.shard(num_shards=2, index=int(held_out), contiguous=True)
        yield split, field, spec["weight"]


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
