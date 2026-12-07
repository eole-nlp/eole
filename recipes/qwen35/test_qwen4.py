# flake8: noqa
r"""Qwen4-35B-A3B NVFP4 (RadixArk) inference and benchmark recipe.

Requires the converted checkpoint at
``$EOLE_MODEL_DIR/Qwen4-35B-A3B-NVFP4-eole`` (see ``eole convert HF``).

With a fixed CUDA context, Eole automatically selects extended graph replay,
grouped NVFP4 weight-only decode, and compatible projection fusions. This recipe
uses an INT4 vocabulary head (group size 128), batch size 1, and no MTP.

To reproduce the mapped-host benchmark, point ``EOLE_MODEL_DIR`` to the parent
directory of the converted checkpoint and run:

    CUDA_VISIBLE_DEVICES=0 EOLE_TORCH_COMPILE=0 BENCH_RUNS=4 MAXLEN=500 CTX=8192 \
        MAPPED_NGRAM_HOST_MEMORY=1 EOLE_DEFER_FEEDBACK=1 NVFP4_PREFILL_MAX_TOKENS=0 \
        python recipes/qwen35/test_qwen4.py

On an RTX 5090 this configuration measured 158.6 tok/s, compared with 156.4 tok/s
with ``EOLE_DEFER_FEEDBACK=0``. An earlier run measured 159.1 tok/s with both
options enabled. These are warm decode medians for the 499 tokens after the
first token of each 500-token response. ``BENCH_RUNS=4`` runs one warmup and
three measured requests.

``MAPPED_NGRAM_HOST_MEMORY=1`` lets the GPU fetch rows directly from 19.07 GiB
of pinned host RAM. The engram stays in host memory. By default Eole stages
the rows through the CPU. ``EOLE_DEFER_FEEDBACK=1`` batches token readback
every eight graphed greedy steps for non-streaming requests. Streaming reads
tokens back immediately.

Set ``NVFP4_PREFILL_MAX_TOKENS=128`` to test packed short prefill. Keep it at 0
to match the measurements above. Set ``NVFP4_PREFILL_ARITHMETIC=w4a4`` on
Blackwell to try native FP4 activation quantization for packed prefill.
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
