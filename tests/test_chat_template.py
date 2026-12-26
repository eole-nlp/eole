"""Offline chat formatting checks for the inference and training paths."""

from types import SimpleNamespace

import pytest
from jinja2.exceptions import TemplateError
from tokenizers import Tokenizer, models, processors

from eole.config.inference import InferenceConfig
from eole.transforms.tokenize_id import HuggingfaceTokenizer
from eole.utils.chat_template import render_chat_template


def render(template, **kwargs):
    return render_chat_template(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
        chat_template=template,
        model_id="test",
        model_path=".",
        **kwargs
    )


@pytest.mark.parametrize(
    "block, expected",
    [
        ("a {% generation %} b {% endgeneration %} c", "a  b  c"),
        ("a {%- generation -%} b {%- endgeneration -%} c", "abc"),
        ("{% for m in messages %}{% generation %}{{ m.content }}{% endgeneration %}{% endfor %}", "ab"),
    ],
)
def test_generation_blocks(block, expected):
    assert render(block) == expected


def test_named_templates():
    templates = [{"name": "tool_use", "template": "tools"}, {"name": "default", "template": "chat"}]
    config = InferenceConfig(chat_template=templates)
    assert config.chat_template == {"default": "chat", "tool_use": "tools"}
    assert render(config.chat_template) == "chat"
    assert render(templates, tools=[{}]) == "tools"
    with pytest.raises(TemplateError, match="Duplicate"):
        render(templates * 2)


def test_chat_special_tokens(tmp_path):
    config = SimpleNamespace(bos_token="<s>", eos_token="</s>")
    text = render("{{ bos_token }}{{ messages[0].content }}{{ eos_token }}{{ messages[1].content }}", config=config)
    assert text == "<s>a</s>b"
    tokenizer = Tokenizer(models.WordLevel({"<s>": 0, "</s>": 1, "a": 2, "b": 3}))
    tokenizer.add_special_tokens(["<s>", "</s>"])
    tokenizer.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    path = str(tmp_path / "tokenizer.json")
    tokenizer.save(path)
    transform = HuggingfaceTokenizer(
        SimpleNamespace(
            transforms_configs=SimpleNamespace(
                huggingface_tokenize=SimpleNamespace(path=path, huggingface_model=None, max_length=None)
            )
        )
    )
    transform.warm_up({"specials": vars(config)})
    assert transform.tokenize_string(text)[0] == [0, 2, 1, 3]
    assert transform.tokenize_string("a")[0] == [0, 2]


def test_onmt_chat_bos_is_a_single_decoder_start():
    from eole.constants import ModelType
    from eole.inputters.text_utils import Numericalizer
    from eole.transforms.tokenize import ONMTTokenizerConfig, ONMTTokenizerTransform

    config = SimpleNamespace(
        seed=0, share_vocab=True, transforms_configs=SimpleNamespace(onmt_tokenize=ONMTTokenizerConfig())
    )
    vocabs = dict(
        src=SimpleNamespace(tokens_to_ids={"<s>": 1, "a": 2}), specials={"bos_token": "<s>"}, decoder_start_token="<s>"
    )
    transform = ONMTTokenizerTransform(config)
    transform.warm_up(vocabs)
    text = render("{{ bos_token }}{{ messages[0].content }}", config=SimpleNamespace(bos_token="<s>"))
    tokens = transform._tokenize(text)
    assert tokens == ["<s>", "a"]
    ids = [vocabs["src"].tokens_to_ids[t] for t in tokens]
    assert Numericalizer(vocabs, ModelType.DECODER)._add_decoder_start_token(ids) == [1, 2]
