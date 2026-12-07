# flake8: noqa
"""Qwen4-35B-A3B NVFP4 (RadixArk) inference/benchmark recipe.

Requires the converted checkpoint at
``$EOLE_MODEL_DIR/Qwen4-35B-A3B-NVFP4-eole`` (see ``eole convert HF``).

With a fixed CUDA context, Eole automatically selects extended graph replay,
grouped NVFP4 decode, and the compatible projection fusions. This recipe also sets:
  * ``vocabulary_quantization="int4"`` reduces weight traffic from the vocabulary
    projection read at each token.
  * Indexed attention gathers only selected KV positions. Group scoring still
    considers the index cache.

Usage:
    CUDA_VISIBLE_DEVICES=0 EOLE_TORCH_COMPILE=0 \
        BENCH_RUNS=4 python recipes/qwen35/test_qwen4.py

With multiple runs, the first is a warmup and the median covers subsequent runs.
Set NVFP4_PREFILL_MAX_TOKENS (for example 128) to benchmark packed short prefill:
with the default 0 a ~30-token prompt spends about 1.35 s in prefill, and about
0.09 s once the packed expert path is admitted (decode rate is unaffected).
Set NVFP4_PREFILL_ARITHMETIC=w4a4 on Blackwell to try native FP4 activation quantization.
Set MAPPED_NGRAM_HOST_MEMORY=1 to pin the host table for GPU-initiated row lookup.
Set EOLE_DEFER_FEEDBACK=0 (or defer_token_feedback=false) to materialize every
sampled token on the host instead of letting the graph decode run ahead (one
drain sync per 8 steps by default).
Set BENCH_RUNS for the number of runs (the first is a warmup), MAXLEN for the
decode budget and CTX for the fixed context length. The vocabulary head is
always quantized to INT4 group 128 here; group scoring, fusion and graph replay
are selected automatically for this architecture.
"""
import os
from statistics import median
from time import perf_counter

from rich import print


def build_config():
    from eole.config.run import PredictConfig

    mydir = os.getenv("EOLE_MODEL_DIR")
    if mydir is None:
        raise RuntimeError("EOLE_MODEL_DIR environment variable is not set")

    return PredictConfig(
        model_path=os.path.join(mydir, "Qwen4-35B-A3B-NVFP4-eole"),
        src="dummy",
        self_attn_backend="flash",
        gpu_ranks=[0],
        compute_dtype="bf16",
        max_length=int(os.environ.get("MAXLEN", "500")),
        context_length=int(os.environ.get("CTX", "8192")),
        batch_size=1,
        beam_size=1,
        top_k=1,
        temperature=0.0,
        report_time=True,
        seed=1,
        nvfp4_prefill_max_tokens=int(os.environ.get("NVFP4_PREFILL_MAX_TOKENS", "0")),
        nvfp4_prefill_arithmetic=os.environ.get("NVFP4_PREFILL_ARITHMETIC", "w4a16"),
        mapped_ngram_host_memory=os.environ.get("MAPPED_NGRAM_HOST_MEMORY", "0") == "1",
        vocabulary_quantization="int4",
        vocabulary_quantization_group_size=128,
    )


def build_test_inputs():
    return [
        "<|im_start|>user\nGenerate a 500 word text talking about George Orwell.<|im_end|>\n<|im_start|>assistant\n",
    ]


def main():
    from eole.inference_engine import InferenceEnginePY

    run_count = int(os.environ.get("BENCH_RUNS", "1"))
    if run_count < 1:
        raise ValueError("BENCH_RUNS must be positive")

    engine = InferenceEnginePY(build_config())
    try:
        timings = []
        for index in range(run_count):
            start = perf_counter()
            _, _, pred = engine.infer_list(build_test_inputs())
            tokens, seconds = engine.predictor.decode_timings[-1]
            rate = tokens / seconds if seconds > 0 else 0.0
            timings.append(rate)
            print(f"run={index + 1} decode={rate:.1f} tok/s decode_tokens={tokens} wall={perf_counter() - start:.2f}s")
        if run_count > 1:
            print(f"warm median decode={median(timings[1:]):.1f} tok/s")
        bar = "#" * 40
        for i, text in enumerate(pred):
            print(f"{bar} example {i} {bar}")
            print(text[0].replace("｟newline｠", "\n")[:500])
    finally:
        engine.terminate()


if __name__ == "__main__":
    main()
