"""Extract the tied Gemma 3 text decoder, then use Eole's existing HF converter."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from .translate import MODEL, REVISION


def text_config(config):
    if not config["tie_word_embeddings"]:
        raise ValueError("This recipe expects TranslateGemma's tied output projection")
    return dict(config, architectures=["Gemma3ForCausalLM"])


def export_decoder(snapshot, temp):
    from safetensors.torch import save_file
    from transformers import Gemma3ForConditionalGeneration

    # Loading through Transformers resolves legacy and current multimodal parameter names.
    model = Gemma3ForConditionalGeneration.from_pretrained(snapshot, dtype="auto")
    config = text_config(model.config.text_config.to_dict())
    decoder = model.model.language_model
    if model.lm_head.weight.data_ptr() != decoder.embed_tokens.weight.data_ptr():
        raise ValueError("The output projection and embeddings must share weights")
    weights = {"model." + key: tensor for key, tensor in decoder.state_dict().items()}
    save_file(weights, temp / "model.safetensors")
    (temp / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for name in (
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        shutil.copyfile(snapshot / name, temp / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="New directory for the original HF snapshot")
    parser.add_argument("--output", type=Path, required=True, help="New directory for Eole weights")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    if args.snapshot.exists() or args.output.exists():
        parser.error("Use new snapshot and output directories")
    snapshot_download(MODEL, revision=REVISION, local_dir=args.snapshot)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        export_decoder(args.snapshot, Path(temp))
        subprocess.run(
            [
                "eole",
                "convert",
                "HF",
                "--model_dir",
                temp,
                "--output",
                str(args.output),
                "--dtype",
                "bf16",
                "--check-tensors",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
