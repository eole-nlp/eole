"""Shared role rendering and input checks for decoder post-training."""


def prepare_tokenizer(tokenizer, specials, vocabs=None):
    tokenizer.no_truncation()
    tokenizer.no_padding()
    tokenizer.encode_special_tokens = True
    pad = tokenizer.token_to_id(specials["pad_token"])
    eos = tokenizer.token_to_id(specials["eos_token"])
    if pad is None or eos is None or pad == eos:
        raise ValueError("Expected distinct EOS and padding tokens in the tokenizer")
    if vocabs is not None:
        if vocabs["decoder_start_token"]:
            raise ValueError("sft_tokenize expects an empty decoder_start_token")
        # A model may have extra rows for vocabulary alignment.
        tokens = tokenizer.get_vocab()
        for side in ("src", "tgt"):
            mapping = vocabs[side].tokens_to_ids
            if any(mapping.get(token) != idx for token, idx in tokens.items()):
                raise ValueError(f"Tokenizer IDs must match the model {side} vocabulary")
    return pad, eos


def encode_text(tokenizer, text, pad, eos):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids or pad in ids or eos in ids:
        raise ValueError("Unexpected empty encoding, padding or EOS inside text")
    return ids


def encode_prompt(tokenizer, text, pad, eos, role="user"):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty prompt text")
    ids = encode_text(tokenizer, f"{role}: {text}\n", pad, eos)
    if role == "user":
        # Separate calls preserve the original token boundary after the newline.
        ids.extend(encode_text(tokenizer, "assistant:", pad, eos))
    return ids


def decoder_context(config):
    decoder = getattr(getattr(config, "model", None), "decoder", None)
    return getattr(decoder, "max_position_embeddings", None)


def check_context(prompt_length, completion_length, *limits):
    # The last token is predicted but never fed back to the decoder.
    required = prompt_length + completion_length - 1
    for limit in limits:
        if limit is not None and required > limit:
            raise ValueError(f"Input requires {required} positions and exceeds the context limit of {limit}")
