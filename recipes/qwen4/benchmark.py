# flake8: noqa
r"""Qwen4-35B-A3B NVFP4 decode benchmark.

Measures warm decode throughput for the converted RadixArk checkpoint at
``$EOLE_MODEL_DIR/Qwen4-35B-A3B-NVFP4-eole``. See README.md in this directory
for the checkpoint preparation, the flags this example sets, and the measured
numbers.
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
