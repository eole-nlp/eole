"""Prepare the pinned Qwen tokenizer and Eole vocabulary for pretrain.yaml."""

import argparse
import hashlib
from pathlib import Path

import yaml
from tokenizers import Tokenizer

from eole.constants import DefaultTokens

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"


def build_vocab_tokens(vocab, size):
    """Preserve all HF IDs, including added tokens and gaps."""
    tokens = [DefaultTokens.VOCAB_PAD + str(i) for i in range(size)]
    for token, idx in vocab.items():
        if not 0 <= idx < size:
            raise ValueError(f"Token ID {idx} outside the configured vocabulary of {size}")
        tokens[idx] = token
    if len(set(tokens)) != size or any(tokens[idx] != token for token, idx in vocab.items()):
        raise ValueError("Duplicate vocabulary token or ID")
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-json", type=Path, help="Local copy of the pinned tokenizer for offline setup")
    args = parser.parse_args()
    source = args.tokenizer_json
    if source is None:
        from huggingface_hub import hf_hub_download

        source = Path(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Expected tokenizer.json from {MODEL} at {REVISION}")
    config = yaml.safe_load(Path("pretrain.yaml").read_text())
    tokenizer = Tokenizer.from_str(data.decode("utf-8"))
    vocab = tokenizer.get_vocab(with_added_tokens=True)
    tokens = build_vocab_tokens(vocab, config["src_vocab_size"])
    eos, pad = vocab[config["eos_token"]], vocab[config["pad_token"]]
    if eos == pad:
        raise ValueError("EOS and padding must have different IDs")
    destination = Path(config["transforms_configs"]["huggingface_tokenize"]["path"])
    if not destination.exists() or destination.read_bytes() != data:
        destination.write_bytes(data)
    Path(config["src_vocab"]).write_text("\n".join(tokens) + "\n", encoding="utf-8")
    print(f"Wrote {len(tokens)} vocabulary entries ({len(vocab)} tokenizer IDs, EOS {eos}, padding {pad})")


if __name__ == "__main__":
    main()
