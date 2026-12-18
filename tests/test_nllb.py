"""Offline regression tests for converted NLLB encoder-decoder inference."""

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from eole.config.data import NestedAllTransformsConfig
from eole.inputters.text_utils import Numericalizer, clean_example
from eole.models.hf_mappings import MODEL_OVERRIDES
from eole.modules.mlp.embeddings import Embeddings
from eole.transforms.misc import SuffixTransform
from eole.transforms.tokenize_id import NllbTokenizer


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "tokenizer.json"
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "Hello": 4, "world": 5}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.add_special_tokens(["</s>", "eng_Latn", "deu_Latn"])
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="$A </s> <unk>", special_tokens=[("</s>", 2), ("<unk>", 3)]
    )
    tokenizer.save(str(path))
    return SimpleNamespace(
        seed=0,
        transforms_configs=NestedAllTransformsConfig(
            huggingface_tokenize={"path": str(path)}, suffix={"src_suffix": "</s>"}
        ),
    )


def test_nllb_language_and_decoder_prefix(config):
    transform = NllbTokenizer(config)
    transform.warm_up()
    example = transform.apply({"src": "Hello world"})
    vocab = SimpleNamespace(tokens_to_ids=transform.tokenizer.get_vocab())
    numericalize = Numericalizer(dict(src=vocab, tgt=vocab, decoder_start_token="</s>", specials={"eos_token": "</s>"}))
    result = numericalize(clean_example(example))
    assert result["src"]["src_ids"] == [6, 4, 5, 2]
    assert result["tgt"]["tgt_ids"] == [2, 7, 2]
    assert transform.apply_reverse([7, 4, 2]) == "Hello"


def test_reversed_direction_and_truncation(config):
    options = config.transforms_configs.nllb_tokenize
    options.src_lang, options.tgt_lang = "deu_Latn", "eng_Latn"
    options.max_length = 3
    transform = NllbTokenizer(config)
    transform.warm_up()
    example = transform.apply({"src": "Hello world"})
    assert example["src_ids"] == [7, 4, 2]
    assert example["tgt_ids"] == [6]
    options.tgt_lang = "bad_Lang"
    with pytest.raises(ValueError, match="language code"):
        NllbTokenizer(config).warm_up()


def test_sentencepiece_source_suffix(config):
    transform = SuffixTransform(config)
    transform.warm_up()
    assert transform.get_specials(config) == ({"</s>"}, set())
    result = transform.apply(dict(src=["eng_Latn", "Hello"], tgt=["deu_Latn"]), corpus_name="infer")
    assert result == dict(src=["eng_Latn", "Hello", "</s>"], tgt=["deu_Latn"])


def test_m2m100_positions():
    mapping = MODEL_OVERRIDES["M2M100ForConditionalGeneration"]["config_from_hf"]
    settings = mapping({}, {"pad_token_id": 1}, {})["embeddings"]
    layer = Embeddings(8, 10, 1, **settings)
    with torch.no_grad():
        layer.embeddings.weight.zero_()
    tokens = torch.tensor([[3, 4]])
    expected = layer.pe.pe[2:4].transpose(0, 1)
    torch.testing.assert_close(layer(tokens), expected)
    torch.testing.assert_close(layer(tokens[:, 1:], step=1), expected[:, 1:])
