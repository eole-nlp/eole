#!/usr/bin/env python3
"""Generate ``vocab.txt`` for from-scratch training with the Qwen3.8-27B tokenizer.

Eole's ``huggingface_tokenize`` transform emits Hugging Face token ids directly,
so the eole vocabulary must list tokens in *exactly* HF id order (pyonmttok
assigns ids by file order and prepends any special token that is missing from
the file, which would shift every id). This script replicates the vocabulary
construction of eole's HF converter (``check_bpe_tokenizer``):

1. ``model.vocab`` tokens sorted by id,
2. padded with ``averyunlikelytoken<i>`` placeholders up to the model's
   ``vocab_size``,
3. ``added_tokens`` written at their exact ids (overwriting placeholders).

Only the *tokenizer* files are fetched (a few MB) — no dataset is downloaded.

Usage (from this directory)::

    python prep_tokenizer_vocab.py                     # fetch tokenizer from HF
    python prep_tokenizer_vocab.py --tokenizer-json /path/to/tokenizer.json \
        --config-json /path/to/config.json             # use local files

Output: ``vocab.txt`` (one token per line, HF id order), ready for
``src_vocab: vocab.txt`` in ``pretrain.yaml`` / ``rl_math.yaml``.
"""

import argparse
import json

from eole.constants import DefaultTokens

DEFAULT_MODEL = "Qwen/Qwen3.8-27B"


def load_json(path_or_repo, filename, token=None):
    """Load a JSON file from a local path or from the HF hub."""
    import os

    if os.path.isfile(path_or_repo):
        with open(path_or_repo, encoding="utf-8") as f:
            return json.load(f)
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(repo_id=path_or_repo, filename=filename, token=token)
    with open(local, encoding="utf-8") as f:
        return json.load(f)


def build_vocab_tokens(tokenizer_json, vocab_size):
    """Replicate eole's converter vocab construction (HF id order)."""
    model_vocab = tokenizer_json["model"]["vocab"]
    if isinstance(model_vocab, dict):
        tokens = [tok for tok, _ in sorted(model_vocab.items(), key=lambda kv: kv[1])]
    else:  # list of [token, id] pairs
        tokens = [tok for tok, _ in sorted(model_vocab, key=lambda kv: kv[1])]
    # pad with placeholders up to vocab_size, then overwrite added tokens by id
    for i in range(vocab_size - len(tokens)):
        tokens.append(DefaultTokens.VOCAB_PAD + str(i))
    for tok in tokenizer_json.get("added_tokens", []):
        tokens[tok["id"]] = tok["content"]
    assert len(tokens) == vocab_size, f"expected {vocab_size} tokens, got {len(tokens)}"
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF model id (tokenizer source)")
    parser.add_argument("--tokenizer-json", default=None, help="local tokenizer.json (skips download)")
    parser.add_argument("--config-json", default=None, help="local config.json (for vocab_size)")
    parser.add_argument("--vocab-size", type=int, default=None, help="override vocab size")
    parser.add_argument("--token", default=None, help="HF token for gated models")
    parser.add_argument("--output", default="vocab.txt", help="output vocab file")
    args = parser.parse_args()

    tokenizer_json = load_json(args.tokenizer_json or args.model, "tokenizer.json", args.token)
    if args.vocab_size is not None:
        vocab_size = args.vocab_size
    else:
        config = load_json(args.config_json or args.model, "config.json", args.token)
        vocab_size = config.get("vocab_size")
        if vocab_size is None:  # VL configs nest the text config
            vocab_size = config.get("text_config", {}).get("vocab_size")
        if vocab_size is None:  # eole-converted configs
            vocab_size = config.get("src_vocab_size")
    if vocab_size is None:
        raise ValueError("could not determine vocab_size; pass --vocab-size")

    tokens = build_vocab_tokens(tokenizer_json, vocab_size)
    with open(args.output, "w", encoding="utf-8") as f:
        for tok in tokens:
            f.write(tok.replace("\n", DefaultTokens.SEP) + "\n")

    print(f"wrote {len(tokens)} tokens to {args.output}")
    for name in ("<|endoftext|>", "<|im_start|>", "<|im_end|>"):
        if name in tokens:
            print(f"  {name} -> id {tokens.index(name)}")


if __name__ == "__main__":
    main()
