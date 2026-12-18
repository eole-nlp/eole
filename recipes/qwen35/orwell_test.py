# flake8: noqa
"""George Orwell smoke test for Qwen3.5.

Sends the stock "500 words about George Orwell" turn through
``InferenceEnginePY`` with the settings this recipe documents, so a converted
checkpoint can be checked end to end in one command::

    EOLE_MODEL_DIR=/path/to/models python recipes/qwen35/orwell_test.py

``--max-length`` (or ``MAXLEN``) caps the reply; ``CTX`` sets the context
window. The model path points at the INT4 conversion of ``Qwen3.5-9B`` that
``README.md`` describes; edit ``MODEL`` below if yours is named differently.
This model has no MTP heads, so no speculative decoding is requested.
"""

import argparse
import os

from rich import print

MODEL = "qwen3.5-9B-int4"


def build_config(max_length):
    from eole.config.run import PredictConfig

    mydir = os.getenv("EOLE_MODEL_DIR")
    if mydir is None:
        raise RuntimeError("EOLE_MODEL_DIR environment variable is not set")

    return PredictConfig(
        model_path=os.path.join(mydir, MODEL),
        src="dummy",
        self_attn_backend="flash",
        gpu_ranks=[0],
        compute_dtype="bf16",
        vocabulary_quantization="int4",
        vocabulary_quantization_group_size=128,
        max_length=max_length,
        context_length=int(os.environ.get("CTX", "8192")),
        length_penalty="avg",
        top_k=1,
        top_p=0.95,
        temperature=0.6,
        beam_size=1,
        seed=1,
        batch_size=1,
        batch_type="sents",
        report_time=True,
        fuse_kvq=True,
        fuse_gate=True,
    )


def build_test_inputs():
    return [
        "<|im_start|>user\nGenerate a 500 word text talking about George Orwell.<|im_end|>\n"
        "<|im_start|>assistant\n thinking\n\n</think>\n\n",
    ]


def postprocess_and_print(pred, test_input):
    for i in range(len(test_input)):
        print(f"{'#' * 40} example {i} {'#' * 40}")
        print(pred[i][0].replace("｟newline｠", "\n"))


def main():
    from eole.inference_engine import InferenceEnginePY

    parser = argparse.ArgumentParser(description="Generate a text about George Orwell.")
    parser.add_argument(
        "--max-length",
        type=int,
        default=int(os.environ.get("MAXLEN", "2048")),
        help="Maximum number of generated tokens (default: 2048, or $MAXLEN).",
    )
    args = parser.parse_args()

    engine = InferenceEnginePY(build_config(args.max_length))
    try:
        test_input = build_test_inputs()
        _, _, pred = engine.infer_list(test_input)
        postprocess_and_print(pred, test_input)
    finally:
        engine.terminate()


if __name__ == "__main__":
    main()
