"""Check an NLLB recipe against a matching local Transformers snapshot."""

import argparse
import gc
import json
from pathlib import Path

import torch
import yaml
from transformers import AutoTokenizer, M2M100ForConditionalGeneration

from eole.config.run import PredictConfig
from eole.inference_engine import InferenceEnginePY


def check_batch(batch, sources, tokenizer, target_id, limit):
    indices = batch["cid_line_number"]
    texts = [sources[i] for i in indices]
    expected = tokenizer(texts, padding=True, truncation=True, max_length=limit, return_tensors="pt")
    torch.testing.assert_close(batch["src"].cpu(), expected.input_ids)
    torch.testing.assert_close(batch["srclen"].cpu(), expected.attention_mask.sum(1))
    # Numericalizer wraps the forced token with decoder start and an ignored EOS.
    prefix = [tokenizer.eos_token_id, target_id, tokenizer.eos_token_id]
    torch.testing.assert_close(batch["tgt"].cpu(), torch.tensor([prefix] * len(indices)))
    return indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings.update(
        gpu_ranks=[0] if args.device == "cuda" else [],
        compute_dtype="fp32",
        beam_size=1,
        n_best=1,
        max_length=args.max_new_tokens,
        max_length_ratio=0,
        min_length=0,
    )
    config = PredictConfig(**settings)
    sources = Path(config.src).read_text(encoding="utf-8").splitlines()
    if not sources or not all(s.strip() for s in sources) or not config.tgt_file_prefix:
        parser.error("Use nonempty source lines and enable tgt_file_prefix")
    transforms = config.transforms_configs
    if "nllb_tokenize" in config.transforms:
        src, tgt = transforms.nllb_tokenize.src_lang, transforms.nllb_tokenize.tgt_lang
        limit = transforms.nllb_tokenize.max_length
    else:
        src, tgt = transforms.prefix.src_prefix, transforms.prefix.tgt_prefix
        limit = 1024
    tokenizer = AutoTokenizer.from_pretrained(args.hf_dir, src_lang=src)
    target_id = tokenizer.convert_tokens_to_ids(tgt)
    if tokenizer.unk_token_id in (target_id, tokenizer.convert_tokens_to_ids(src)):
        parser.error("Unknown NLLB language code")
    engine = InferenceEnginePY(config)
    try:
        seen = []
        for batch, _ in engine._build_inference_iterator():
            seen.extend(check_batch(batch, sources, tokenizer, target_id, limit))
        if sorted(seen) != list(range(len(sources))):
            raise ValueError("Incomplete source coverage")
        _, _, predictions = engine.infer_list(sources)
    finally:
        engine.terminate()
    del engine
    gc.collect()
    if len(predictions) != len(sources):
        raise ValueError("Incomplete predictions")
    model = (
        M2M100ForConditionalGeneration.from_pretrained(args.hf_dir, attn_implementation="eager")
        .float()
        .to(args.device)
        .eval()
    )
    differences = []
    for i, source in enumerate(sources):
        inputs = tokenizer(source, return_tensors="pt", truncation=True, max_length=limit).to(args.device)
        ids = model.generate(
            **inputs,
            forced_bos_token_id=target_id,
            num_beams=1,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            forced_eos_token_id=None
        )
        reference = tokenizer.decode(ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if reference != predictions[i][0]:
            differences.append(i + 1)
    print(json.dumps(dict(segments=len(sources), input_ids_match=True, greedy_mismatch_lines=differences)))
    if differences:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
