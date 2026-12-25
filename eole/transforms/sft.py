"""Role-aware decoder-only supervision for JSONL conversations and paired text."""

import json
from typing import Literal

from pydantic import Field, field_validator

from eole.transforms import register_transform
from eole.transforms.tokenize_id import HuggingfaceTokenizer, HuggingfaceTokenizerConfig


class SFTConfig(HuggingfaceTokenizerConfig):
    loss_on: Literal["full", "completion", "assistant"] = "assistant"
    max_completion_length: int | None = Field(default=None, ge=1)

    @field_validator("max_length")
    @classmethod
    def validate_context_length(cls, value):
        if value is not None and value < 2:
            raise ValueError("SFT max_length must be at least 2")
        return value


@register_transform(name="sft_tokenize")
class SFTTokenizer(HuggingfaceTokenizer):
    """Render a role-labelled conversation and select which next tokens receive loss."""

    config_model = SFTConfig

    def warm_up(self, vocabs=None):
        super().warm_up(vocabs)
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.tokenizer.encode_special_tokens = True
        specials = vocabs["specials"] if vocabs is not None else vars(self.full_config)
        self.eos = self.tokenizer.token_to_id(specials["eos_token"])
        self.pad = self.tokenizer.token_to_id(specials["pad_token"])
        if vocabs is not None:
            if vocabs["decoder_start_token"]:
                raise ValueError("sft_tokenize expects an empty decoder_start_token")
            for side in ("src", "tgt"):
                mapping = vocabs[side].tokens_to_ids
                if any(mapping.get(token) != idx for token, idx in self.tokenizer.get_vocab().items()):
                    raise ValueError("SFT tokenizer IDs must match the model vocabulary")
        if self.eos is None or self.pad is None or self.eos == self.pad:
            raise ValueError("sft_tokenize requires distinct EOS and padding tokens in the tokenizer")
        if getattr(getattr(self.full_config, "training", None), "zero_out_prompt_loss", False):
            raise ValueError("sft_tokenize replaces zero_out_prompt_loss. Disable the legacy mask.")
        self.artifacts = ["path"]

    def encode(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if self.pad in ids or self.eos in ids:
            raise ValueError("Unexpected padding or EOS inside SFT text")
        return ids

    def apply(self, example, is_train=False, stats=None, **kwargs):
        infer = example.get("cid") == "infer"
        if example.get("tgt") is not None:
            messages = [{"role": "user", "content": example["src"]}, {"role": "assistant", "content": example["tgt"]}]
        else:
            record = json.loads(example["src"]) if isinstance(example["src"], str) else example["src"]
            messages = record["messages"] if isinstance(record, dict) else record
        if not isinstance(messages, list) or not messages:
            raise ValueError("Expected a nonempty messages list")
        ids, mask = [], []
        full = self.config.loss_on == "full"
        boundary = None
        expected = "user"
        for index, message in enumerate(messages):
            role, text = message["role"], message["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Each message needs nonempty text")
            if role == "system" and index == 0:
                pass
            elif role == expected:
                expected = "assistant" if role == "user" else "user"
            else:
                raise ValueError("Expected optional system followed by alternating user and assistant messages")
            if role == "assistant":
                if index == len(messages) - 1:
                    boundary = len(ids)
                content = self.encode(text) + [self.eos]
                supervise = full or self.config.loss_on == "assistant" or index == len(messages) - 1
                ids.extend(content)
                mask.extend([supervise] * len(content))
            else:
                header = self.encode(f"{role}: {text}\n")
                if role == "user":
                    header.extend(self.encode("assistant:"))
                ids.extend(header)
                mask.extend([full] * len(header))
        limit = self.config.max_length or len(ids)
        if infer:
            if expected != "assistant":
                raise ValueError("Inference requires a final user message")
            ids = ids[-limit:]
        else:
            if not boundary:
                raise ValueError("Training requires a final assistant response and prompt")
            # Reserve at least one context token. Never fabricate EOS at a cut.
            end = min(len(ids), boundary + min(limit, self.config.max_completion_length or limit))
            training = getattr(self.full_config, "training", None)
            if end < len(ids) and getattr(training, "rl_algorithm", None) in ("reinforce", "grpo"):
                raise ValueError(
                    "Truncated reward reference. Increase max_completion_length and max_length "
                    "to include the complete answer and EOS."
                )
            start = max(0, end - limit - 1)
            ids = ids[start:end]
            example["loss_mask"] = mask[start:end]
        example["src_ids"] = ids
        example["src"] = [self.tokenizer.id_to_token(i) for i in ids]
        example["tgt"] = None
        return example
