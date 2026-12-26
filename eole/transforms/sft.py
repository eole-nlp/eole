"""Role-aware decoder-only supervision for JSONL conversations and paired text."""

import json
from typing import Literal

from pydantic import Field, field_validator

from eole.inputters.decoder_text import check_context, decoder_context, encode_prompt, encode_text, prepare_tokenizer
from eole.transforms import register_transform
from eole.transforms.tokenize_id import HuggingfaceTokenizer, HuggingfaceTokenizerConfig


def validate_sft_messages(messages, *, infer):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty messages list")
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
    if infer and expected != "assistant":
        raise ValueError("Inference requires a final user message")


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
        self.vocabs = vocabs  # Keep the checkpoint vocabulary when workers unpickle this transform.
        specials = vocabs["specials"] if vocabs is not None else vars(self.full_config)
        self.pad, self.eos = prepare_tokenizer(self.tokenizer, specials, vocabs)
        if getattr(getattr(self.full_config, "training", None), "zero_out_prompt_loss", False):
            raise ValueError("sft_tokenize replaces zero_out_prompt_loss. Disable the legacy mask.")
        self.artifacts = ["path"]

    def apply(self, example, is_train=False, stats=None, **kwargs):
        try:
            return self._render(example)
        except (ValueError, KeyError, TypeError) as exc:
            if "cid_line_number" not in example:
                raise
            raise ValueError(f"{example.get('cid', 'corpus')}:{example['cid_line_number'] + 1}: {exc}") from exc

    def _render(self, example):
        infer = example.get("cid") == "infer"
        if example.get("tgt") is not None:
            messages = [{"role": "user", "content": example["src"]}, {"role": "assistant", "content": example["tgt"]}]
        else:
            record = json.loads(example["src"]) if isinstance(example["src"], str) else example["src"]
            messages = record["messages"] if isinstance(record, dict) else record
        validate_sft_messages(messages, infer=infer)
        ids, mask = [], []
        full = self.config.loss_on == "full"
        boundary = None
        for index, message in enumerate(messages):
            role, text = message["role"], message["content"]
            if role == "assistant":
                if index == len(messages) - 1:
                    boundary = len(ids)
                content = encode_text(self.tokenizer, text, self.pad, self.eos) + [self.eos]
                supervise = full or self.config.loss_on == "assistant" or index == len(messages) - 1
                ids.extend(content)
                mask.extend([supervise] * len(content))
            else:
                header = encode_prompt(self.tokenizer, text, self.pad, self.eos, role)
                ids.extend(header)
                mask.extend([full] * len(header))
        limit = self.config.max_length or len(ids)
        if infer:
            ids = ids[-limit:]
        else:
            if not boundary:
                raise ValueError("Training requires a final assistant response and prompt")
            # Reserve at least one context token. Never fabricate EOS at a cut.
            end = min(len(ids), boundary + min(limit, self.config.max_completion_length or limit))
            training = getattr(self.full_config, "training", None)
            if getattr(training, "rl_algorithm", None) in ("reinforce", "grpo"):
                if end < len(ids):
                    raise ValueError("Truncated reward reference. Include the complete answer and EOS.")
                width = max(len(ids) - boundary, training.rl_gen_max_length)
                check_context(boundary, width, self.config.max_length, decoder_context(self.full_config))
            start = max(0, end - limit - 1)
            ids = ids[start:end]
            example["loss_mask"] = mask[start:end]
        example["src_ids"] = ids
        example["src"] = [self.tokenizer.id_to_token(i) for i in ids]
        example["tgt"] = None
        return example
