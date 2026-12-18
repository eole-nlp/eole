# flake8: noqa
"""George Orwell smoke test for Qwen3.8.

Sends the stock "500 words about George Orwell" turn through
``InferenceEnginePY`` with the settings this recipe documents, so a converted
checkpoint can be checked end to end in one command::

    EOLE_MODEL_DIR=/path/to/models python recipes/qwen38/orwell_test.py

The defaults mirror ``test_inference3.py`` in ``recipes/qwen35``: native MTP
with three drafts, FP8 KV cache, INT4 queries/keys/values and gate/up packing.
``--dflash2`` swaps the native drafter for the external DFlash2 one stored under
the checkpoint's ``dflash2/`` directory, which is what ``dflash2.py`` measures.

``--max-length`` (or ``MAXLEN``) caps the reply; ``CTX`` sets the context
window. Edit ``MODEL`` below if your conversion is named differently.
"""

import argparse
import os

from rich import print

MODEL = "Qwen3.8-27B-INT4"


def build_config(max_length, dflash2=False, dflash2_quantization="none"):
    from eole.config.run import PredictConfig

    mydir = os.getenv("EOLE_MODEL_DIR")
    if mydir is None:
        raise RuntimeError("EOLE_MODEL_DIR environment variable is not set")

    model_path = os.path.join(mydir, MODEL)
    return PredictConfig(
        model_path=model_path,
        src="dummy",
        self_attn_backend="flash",
        self_speculative_decoding=True,
        self_speculative_num_tokens=3,
        dflash2_model=os.path.join(model_path, "dflash2") if dflash2 else None,
        dflash2_quantization=dflash2_quantization,
        vocabulary_quantization="int4",
        vocabulary_quantization_group_size=128,
        max_length=max_length,
        context_length=int(os.environ.get("CTX", "64000")),
        # FP8 KV requires the static cache layout README.md documents.
        dynamic_shapes=False,
        prefill_cache_size=0,
        gpu_ranks=[0],
        compute_dtype="bf16",
        kv_cache_dtype="fp8_e4m3",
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
    parser.add_argument("--dflash2", action="store_true", help="Use the external DFlash2 drafter instead of native MTP")
    parser.add_argument("--dflash2-quantization", choices=["none", "int8"], default="none")
    args = parser.parse_args()
    if args.dflash2_quantization != "none" and not args.dflash2:
        parser.error("--dflash2-quantization requires --dflash2")

    engine = InferenceEnginePY(build_config(args.max_length, args.dflash2, args.dflash2_quantization))
    try:
        test_input = build_test_inputs()
        _, _, pred = engine.infer_list(test_input)
        postprocess_and_print(pred, test_input)
    finally:
        engine.terminate()


if __name__ == "__main__":
    main()
