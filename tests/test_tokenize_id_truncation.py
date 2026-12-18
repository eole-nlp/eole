"""`max_length` on the HuggingFace tokenizer transform is actually applied.

The option used to be parsed into the transform and never read, so tokenization
was never truncated. It now configures the tokenizer's own truncation.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("tokenizers")

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

from eole.transforms.tokenize_id import HuggingfaceTokenizer, HuggingfaceTokenizerConfig  # noqa: E402


def build_tokenizer(path):
    tokenizer = Tokenizer(models.WordLevel({"a": 0, "b": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path))
    return path


def build_transform(path, max_length):
    config = HuggingfaceTokenizerConfig(path=str(path), max_length=max_length)
    return HuggingfaceTokenizer(SimpleNamespace(transforms_configs=SimpleNamespace(huggingface_tokenize=config)))


def test_max_length_truncates_the_tokenized_ids(tmp_path):
    transform = build_transform(build_tokenizer(tmp_path / "tokenizer.json"), max_length=3)
    transform.warm_up()

    example = transform.apply({"src": "a b a b a b"})

    assert len(example["src_ids"]) == 3


def test_without_max_length_the_ids_are_kept_whole(tmp_path):
    transform = build_transform(build_tokenizer(tmp_path / "tokenizer.json"), max_length=None)
    transform.warm_up()

    example = transform.apply({"src": "a b a b a b"})

    assert len(example["src_ids"]) == 6
