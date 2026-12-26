"""Compare hybrid decoder checkpoints on a fixed JSONL prompt set."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
from sacrebleu import corpus_chrf
from tokenizers import Tokenizer

from eole.inputters.decoder_text import check_context, decoder_context, encode_prompt, prepare_tokenizer
from eole.inputters.inputter import dict_to_vocabs
from eole.models.model_saver import get_metadata
from eole.models.registry import get_model_class
from eole.training.completion import score_completions
from eole.training.rollout import generate


def load(path, tok):
    metadata = get_metadata(str(path))
    config = metadata["config"]
    vocabs = dict_to_vocabs(metadata["vocab"])
    pad, eos = prepare_tokenizer(tok, vocabs["specials"], vocabs)
    config.training.train_from = str(path)
    model = get_model_class(config.model).for_training(config.model, vocabs, config.training, metadata, device_id=0)
    return model.requires_grad_(False).eval(), pad, eos, decoder_context(config)


def summarize(rows):
    n = sum(row["length"] for row in rows)
    return dict(
        accuracy=mean(row["correct"] for row in rows),
        reward=mean(row["reward"] for row in rows),
        length=n / len(rows),
        entropy=sum(row["entropy_sum"] for row in rows) / n,
        log_ratio=sum(row["log_ratio_sum"] for row in rows) / n,
    )


@torch.no_grad()
def evaluate(model, reference, tok, examples, seed, limit, greedy):
    model, pad, eos, context = model
    reference, ref_pad, ref_eos, ref_context = reference
    if (pad, eos) != (ref_pad, ref_eos):
        raise ValueError("Reference padding or EOS mismatch")
    rows = []
    for i, example in enumerate(examples):
        torch.manual_seed(seed + i)
        ids = encode_prompt(tok, example["prompt"], pad, eos)
        check_context(len(ids), limit, context, ref_context)
        prompt = torch.tensor(ids, device=next(model.parameters()).device)
        answer = generate(model, prompt, pad, eos, limit, greedy)
        out = score_completions(model, [prompt], [answer], pad, entropy=True, exclude_pad=True)
        ref = score_completions(reference, [prompt], [answer], pad, exclude_pad=True)
        text = tok.decode(answer.tolist(), skip_special_tokens=True).strip()
        gold = example["answer"].strip()
        rows.append(
            dict(
                **example,
                prediction=text,
                length=len(answer),
                correct=text.casefold() == gold.casefold(),
                reward=corpus_chrf([text], [[gold]]).score,
                entropy_sum=out["entropy"].sum().item(),
                log_ratio_sum=(out["sequence_log_probs"] - ref["sequence_log_probs"]).item()
            )
        )
    return dict(summary=summarize(rows), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("eval.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    examples = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if not examples:
        parser.error("Empty evaluation data")
    report = dict(
        seed=args.seed,
        limit=args.limit,
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        models=[],
    )
    base = load(args.models[0], tok)
    for i, path in enumerate(args.models):
        model = load(path, tok) if i else base
        result = dict(checkpoint=str(path.resolve()))
        for mode in ("sample", "greedy"):
            result[mode] = evaluate(model, base, tok, examples, args.seed, args.limit, mode == "greedy")
        report["models"].append(result)
        del model
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
