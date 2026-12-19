"""Capture eager, single-request greedy target decisions without changing the engine."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch


def prompt(text):
    return (
        f"<|im_start|>user｟newline｠{text}<|im_end|>｟newline｠"
        "<|im_start|>assistant｟newline｠<think>｟newline｠｟newline｠</think>｟newline｠｟newline｠"
    )


def capture(engine, source):
    from eole.predict.greedy_search import GreedySearchLM

    chunks = []
    single = GreedySearchLM.advance
    bulk = GreedySearchLM.advance_speculative

    def record(ids, scores):
        # Exclude the selected ID explicitly: torch.topk can order ties differently.
        ids = ids.reshape(-1, 1)
        scores = scores.reshape(len(ids), -1).float()
        values, indices = scores.topk(2)
        other = (indices[:, :1] == ids).long()
        chunks.append((ids, scores.gather(1, ids), indices.gather(1, other), values.gather(1, other)))

    def advance(strategy, log_probs, attn):
        single(strategy, log_probs, attn)
        record(strategy.current_predictions, log_probs)

    def verify(strategy, token_ids, log_probs, count, finished):
        emitted = bulk(strategy, token_ids, log_probs, count, finished)
        record(emitted, log_probs[:, :count])
        return emitted

    with patch.object(GreedySearchLM, "advance", advance), patch.object(GreedySearchLM, "advance_speculative", verify):
        text = engine.infer_list([source])[2][0][0]
    if not chunks:
        raise RuntimeError("No eager greedy decisions captured")
    rows = []
    for chunk, tensors in enumerate(chunks):
        for offset, (token, score, runner, second) in enumerate(zip(*(t.flatten().tolist() for t in tensors))):
            rows.append(
                dict(token=token, score=score, runner=runner, margin=score - second, chunk=chunk, offset=offset)
            )
    predictor = engine.predictor
    return dict(
        text=text,
        steps=rows,
        drafted=getattr(predictor, "_speculative_drafted_tokens", 0),
        accepted=getattr(predictor, "_speculative_accepted_tokens", 0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mode", choices=["greedy", "mtp", "int8"], required=True)
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.txt"))
    parser.add_argument("--references", type=Path)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--draft", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=0, help="Additional uninstrumented timed passes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.limit, args.draft) < 1 or args.repeats < 0:
        parser.error("Use a new report, positive token counts and nonnegative repeats")
    import torch
    import eole
    from benchmarks.parity.identity import checkpoint
    from eole.config.run import PredictConfig
    from eole.inference_engine import InferenceEnginePY

    if eole.EOLE_TORCH_COMPILE:
        parser.error("Set EOLE_TORCH_COMPILE=0 for eager diagnostics")
    prompts = args.prompts.read_text().splitlines()
    refs = args.references.read_text().splitlines() if args.references else None
    if not prompts or not all(prompts) or (refs is not None and (len(refs) != len(prompts) or not all(refs))):
        parser.error("Supply nonempty aligned input and reference lines")
    sources = [prompt("Translate into German. Output only the translation. " + p if refs else p) for p in prompts]
    config = PredictConfig(
        model_path=str(args.model),
        src=str(args.prompts),
        gpu_ranks=[0],
        world_size=1,
        compute_dtype="bf16",
        self_attn_backend="flash",
        beam_size=1,
        n_best=1,
        top_k=1,
        top_p=0.0,
        min_length=0,
        max_length=args.limit,
        max_length_ratio=0,
        context_length=2048,
        batch_size=1,
        batch_type="sents",
        prefill_cache_size=0,
        prefill_chunk_size=0,
        self_speculative_decoding=args.mode == "mtp",
        self_speculative_num_tokens=args.draft,
        extended_greedy_cuda_graph=False,
        dense_quantization="int8" if args.mode == "int8" else "none",
        fuse_gate=False,
        fuse_kvq=False,
    )
    fingerprint = checkpoint(args.model)
    engine = InferenceEnginePY(config)
    try:
        engine.infer_list(sources[:1])
        quantized = sum(bool(getattr(m, "_runtime_dense_int8", False)) for m in engine.predictor.model.modules())
        if args.mode == "int8" and not quantized:
            raise RuntimeError("No dense INT8 projections installed")
        results = []
        for i, source in enumerate(sources):
            result = capture(engine, source)
            if args.mode == "mtp" and not result["drafted"]:
                raise RuntimeError(f"No MTP drafts observed for prompt {i}")
            if not result["text"].strip() or len(result["steps"]) > args.limit:
                raise RuntimeError(f"Invalid output for prompt {i}")
            results.append(result)
            print(i, len(result["steps"]), result["drafted"], flush=True)
        durations = []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            texts = [engine.infer_list([s])[2][0][0] for s in sources]
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
            if texts != [r["text"] for r in results]:
                raise RuntimeError("Timed replay text changed")
        report = dict(
            model=fingerprint,
            mode=args.mode,
            draft=args.draft,
            limit=args.limit,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            dense_int8=quantized,
            results=results,
            seconds=durations,
            inputs=hashlib.sha256(json.dumps([sources, refs]).encode()).hexdigest(),
        )
        if durations:
            report["tokens_s"] = sum(len(r["steps"]) for r in results) / statistics.median(durations)
        if refs:
            from sacrebleu.metrics import CHRF

            report["chrf"] = CHRF().corpus_score([r["text"] for r in results], [refs]).score
        with args.output.open("x") as f:
            json.dump(report, f, allow_nan=False)
    finally:
        engine.terminate()


if __name__ == "__main__":
    main()
