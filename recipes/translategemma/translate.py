"""Text-only TranslateGemma recipe. Run with python -m recipes.translategemma.translate."""

import argparse
import json
from pathlib import Path

MODEL = "google/translategemma-4b-it"
REVISION = "10042cb0e6e7fdce748996a71dc3dc432a4e0c89"
FIXTURES = [
    ("en", "de", "The last train leaves at half past six."),
    ("fr", "en", "Où avez-vous laissé les clés ?"),
    ("en", "zh", "Save the changes before closing the window."),
    ("de", "fr", "Der Eintritt ist für Kinder kostenlos."),
]


def prompt_ids(tokenizer, source, target, text):
    if not text.strip() or not source or not target or source == target:
        raise ValueError("Provide text and two different language codes")
    content = dict(type="text", source_lang_code=source, target_lang_code=target, text=text)
    message = [{"role": "user", "content": [content]}]
    prompt = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    # The checkpoint template already emits BOS. Preserve all whitespace and turn delimiters.
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not ids or ids[0] != tokenizer.bos_token_id or ids.count(tokenizer.bos_token_id) != 1:
        raise ValueError("Expected exactly one leading BOS from the TranslateGemma template")
    return ids


def stop_ids(tokenizer):
    turn = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if turn is None or turn == tokenizer.unk_token_id or tokenizer.eos_token_id is None:
        raise ValueError("Missing TranslateGemma stop token")
    return sorted({tokenizer.eos_token_id, turn})


def continuation(ids, stops):
    for index, token in enumerate(ids):
        if token in stops:
            return ids[:index]
    return ids


def padded_batch(rows, pad, device):
    import torch

    width = max(map(len, rows))
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in rows], device=device)
    lengths = torch.tensor(list(map(len, rows)), device=device)
    return ids, lengths


class EoleTranslator:
    """Feed the exact same rendered token IDs to the native greedy decoder."""

    def __init__(
        self, path, tokenizer, limit, device="cuda:0", *, flash=False, context_length=4096, cpu_backend="native"
    ):
        from eole.config.run import PredictConfig
        from eole.inference_engine import InferenceEnginePY

        self.device = device
        self.pad = tokenizer.pad_token_id
        self.stops = stop_ids(tokenizer)
        config = PredictConfig(
            model_path=str(path),
            src="unused",
            gpu_ranks=[] if device == "cpu" else [0],
            compute_dtype="fp32" if device == "cpu" else "bf16",
            self_attn_backend="flash" if flash else "pytorch",
            fuse_kvq=True if flash else None,
            fuse_gate=True if flash else None,
            dynamic_shapes=False if flash else None,
            top_k=1,
            top_p=0.0,
            beam_size=1,
            max_length=limit,
            max_length_ratio=0,
            context_length=context_length,
            cpu_backend=cpu_backend,
            prefill_cache_size=0,
            report_time=False,
        )
        self.engine = InferenceEnginePY(config)
        if flash and self.engine.predictor.self_attn_backend != "flash":
            self.close()
            raise RuntimeError("The requested FlashAttention backend is unavailable")
        predictor = self.engine.predictor
        if predictor._tgt_pad_idx != self.pad:
            self.close()
            raise ValueError("Converted PAD ID differs from the original tokenizer")
        predictor._tgt_eos_idx = self.stops

    def generate(self, rows):
        ids, lengths = padded_batch(rows, self.pad, self.device)
        batch = {"src": ids, "srclen": lengths, "left_pad": True}
        result = self.engine.predictor.predict_batch(batch, attn_debug=False)
        return [continuation(group[0].tolist(), self.stops) for group in result["predictions"]]

    def close(self):
        self.engine.terminate()


class HFTranslator:
    def __init__(self, path, tokenizer, limit, device="cuda:0"):
        import torch
        from transformers import Gemma3ForConditionalGeneration

        self.device = device
        self.limit = limit
        self.pad = tokenizer.pad_token_id
        self.stops = stop_ids(tokenizer)
        self.model = (
            Gemma3ForConditionalGeneration.from_pretrained(
                path, dtype=torch.float32 if device == "cpu" else torch.bfloat16, attn_implementation="sdpa"
            )
            .eval()
            .to(device)
        )

    def generate(self, rows, **cache_options):
        import torch
        from transformers import GenerationConfig

        ids, lengths = padded_batch(rows, self.pad, self.device)
        width = ids.shape[1]
        mask = torch.arange(width, device=self.device)[None, :] >= width - lengths[:, None]
        config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=self.limit,
            eos_token_id=self.stops,
            pad_token_id=self.pad,
            use_cache=True,
            **cache_options,
        )
        # Eole configures process-wide CUDA backends. Restore SDPA choices for the reference run.
        from torch.nn.attention import SDPBackend, sdpa_kernel

        kernels = [SDPBackend.MATH, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
        with torch.inference_mode(), sdpa_kernel(kernels):
            output = self.model.generate(input_ids=ids, attention_mask=mask.long(), generation_config=config)
        return [continuation(row, self.stops) for row in output[:, width:].tolist()]

    def close(self):
        del self.model


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--eole", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--compare", action="store_true", help="Also generate with the original Transformers model")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot)
    prompts = [prompt_ids(tokenizer, *row) for row in FIXTURES]
    report = [
        dict(source=src, target=tgt, text=text, prompt_ids=ids) for (src, tgt, text), ids in zip(FIXTURES, prompts)
    ]
    engines = {"eole": EoleTranslator}
    if args.compare:
        engines["transformers"] = HFTranslator
    for name, cls in engines.items():
        engine = cls(args.eole if name == "eole" else args.snapshot, tokenizer, 128, args.device)
        try:
            for row, prompt in zip(report, prompts):
                (ids,) = engine.generate([prompt])
                row[name] = dict(ids=ids, text=tokenizer.decode(ids, skip_special_tokens=True))
                print(name, row[name]["text"])
        finally:
            engine.close()
    if args.compare:
        for row in report:
            row["first_difference"] = first_difference(row["eole"]["ids"], row["transformers"]["ids"])
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if any(not row[name]["text"].strip() or len(row[name]["ids"]) >= 128 for row in report for name in engines):
        raise SystemExit("Empty or capped translation. Inspect the report.")
    if any(row.get("first_difference") is not None for row in report):
        raise SystemExit("Greedy continuations differ. Inspect the report before drawing conclusions.")


if __name__ == "__main__":
    main()
