"""Tokenization transforms that also numericalize, such as HF, or Mistral"""

import os
from eole.utils.logging import logger
from eole.transforms import register_transform
from .transform import Transform, TransformConfig  # , ObservableStats
from pydantic import Field
from eole.constants import DefaultTokens


class BaseIdTokenizerConfig(TransformConfig):
    path: str | None = Field(
        default=None,
        description="Path to a local ``tokenizer.json`` to load instead of downloading one.",
    )


class HuggingfaceTokenizerConfig(BaseIdTokenizerConfig):
    huggingface_model: str | None = Field(
        default=None,
        description="HuggingFace model ID whose tokenizer is downloaded and used.",
    )
    max_length: int | None = Field(
        default=None,
        description="Truncate examples to this many tokens.",
    )


class IntTokenizerTransform(Transform):
    """IntTokenizer transform abstract class."""

    config_model = BaseIdTokenizerConfig
    output_type = "ids"

    def __init__(self, config):
        super().__init__(config)

    def _parse_config(self):
        # self.model_name = self.config.model_name
        self.path = self.config.path

    def warm_up(self, vocabs=None):
        # TODO: factorize here
        raise NotImplementedError


@register_transform(name="huggingface_tokenize")
class HuggingfaceTokenizer(IntTokenizerTransform):
    config_model = HuggingfaceTokenizerConfig

    def __init__(self, config):
        super().__init__(config)

    def _parse_config(self):
        super()._parse_config()
        self.huggingface_model = self.config.huggingface_model
        self.max_length = self.config.max_length
        self.artifacts = ["path"]

    def warm_up(self, vocabs=None):
        # from tokenizers.processors import TemplateProcessing
        from tokenizers import Tokenizer

        if self.path is not None:
            if os.path.exists(self.path):
                self.tokenizer = Tokenizer.from_file(self.path)
            else:
                raise FileNotFoundError(self.path)
            logger.info(f"Initialized tokenizers from local file: {self.path}")
        elif self.huggingface_model is not None:
            self.tokenizer = Tokenizer.from_pretrained(self.huggingface_model)
            logger.info(f"Initialized tokenizers from HF model: {self.huggingface_model}")
        else:
            raise RuntimeError(f"Either model_name or path must be configured for {self.name} transform")
        bos = (vocabs or {}).get("specials", {}).get("bos_token")
        self.bos_id = self.tokenizer.token_to_id(bos) if bos else None
        if self.max_length is not None:
            # without this the option is accepted and silently ignored
            self.tokenizer.enable_truncation(max_length=self.max_length)
            logger.info(f"Truncating tokenized examples to {self.max_length} tokens")
        """
        Previous version from FH
        # https://github.com/huggingface/transformers/issues/22794#issuecomment-2092623992
        # bos = self.tokenizers["tgt"].bos_token
        # bos_id = self.tokenizers["tgt"].bos_token_id
        eos = self.tokenizers["tgt"].eos_token
        eos_id = self.tokenizers["tgt"].eos_token_id
        self.tokenizers["tgt"]._tokenizer.post_processor = TemplateProcessing(
            single=f"$A:0 {eos}:0",
            pair=f"$A:0 {eos}:0 $B:1 {eos}:1",
            special_tokens=[
                # (f"{bos}", bos_id),
                (f"{eos}", eos_id)
            ],
        )
        if used with a single tokenizer should be: vn1/1/2026
        bos = self.tokenizers["tgt"].bos_token
        bos_id = self.tokenizers["tgt"].bos_token_id
        eos = self.tokenizers["tgt"].eos_token
        eos_id = self.tokenizers["tgt"].eos_token_id
        self.tokenizers["tgt"]._tokenizer.post_processor = TemplateProcessing(
            single=f"{bos}:0 $A:0 {eos}:0",
            pair=f"{bos}:0 $A:0 {eos}:0 {bos}:1 $B:1 {eos}:1",
            special_tokens=[(f"{bos}", bos_id), (f"{eos}", eos_id)],
        )
        """

    def tokenize_string(self, string, side="src", is_train=False):
        encoding = self.tokenizer.encode(string.replace(DefaultTokens.SEP, "\n"))
        ids = encoding.ids
        # A template may already supply the BOS added by the HF post-processor.
        if (
            side == "src"
            and self.bos_id is not None
            and ids[:2] == [self.bos_id, self.bos_id]
            and encoding.special_tokens_mask[:2] == [1, 0]
        ):
            return ids[1:], encoding.tokens[1:]
        return ids, encoding.tokens

    def apply(self, example, is_train=False, stats=None, **kwargs):
        assert isinstance(example["src"], str), "HuggingfaceTokenizer requires a string as input"
        example["src_ids"], example["src"] = self.tokenize_string(example["src"], side="src", is_train=is_train)
        if example.get("tgt", None) is not None:
            example["tgt_ids"], example["tgt"] = self.tokenize_string(example["tgt"], side="tgt", is_train=is_train)
        return example

    def apply_reverse(self, predicted):
        detokenized = self.tokenizer.decode(predicted).replace("\n", DefaultTokens.SEP)
        return detokenized


class NllbTokenizerConfig(TransformConfig):
    src_lang: str = Field(default="eng_Latn", description="NLLB source language and script code.")
    tgt_lang: str = Field(default="deu_Latn", description="NLLB target language forced at the first decoder step.")
    max_length: int = Field(default=1024, ge=2, description="Maximum source length including language and EOS.")


@register_transform(name="nllb_tokenize")
class NllbTokenizer(IntTokenizerTransform):
    """NLLB translation with the converted HF tokenizer and a forced target prefix."""

    config_model = NllbTokenizerConfig

    def _parse_config(self):
        self.path = self.full_config.transforms_configs.huggingface_tokenize.path

    def warm_up(self, vocabs=None):
        from tokenizers import Tokenizer
        from tokenizers.processors import TemplateProcessing

        if not self.path:
            raise ValueError("nllb_tokenize requires a converted huggingface_tokenize.path")
        self.tokenizer = Tokenizer.from_file(self.path)
        src, tgt = self.config.src_lang, self.config.tgt_lang
        for lang in (src, tgt):
            token_id = self.tokenizer.token_to_id(lang)
            if token_id is None or token_id not in self.tokenizer.get_added_tokens_decoder() or "_" not in lang:
                raise ValueError(f"Unknown NLLB language code: {lang}")
        self.target_id = self.tokenizer.token_to_id(tgt)
        # Raw NLLB tokenizer.json can still contain the legacy EOS, UNK suffix.
        self.tokenizer.post_processor = TemplateProcessing(
            single=f"{src} $A </s>",
            special_tokens=[(token, self.tokenizer.token_to_id(token)) for token in (src, "</s>")],
        )
        self.tokenizer.enable_truncation(max_length=self.config.max_length)

    def apply(self, example, is_train=False, stats=None, **kwargs):
        if is_train or example.get("tgt"):
            raise ValueError("nllb_tokenize expects source-only translation input")
        encoded = self.tokenizer.encode(example["src"].replace(DefaultTokens.SEP, "\n"))
        example.update(src=encoded.tokens, src_ids=encoded.ids, tgt=[self.config.tgt_lang], tgt_ids=[self.target_id])
        return example

    def apply_reverse(self, predicted):
        return self.tokenizer.decode(predicted).replace("\n", DefaultTokens.SEP)
