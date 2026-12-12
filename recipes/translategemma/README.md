# TranslateGemma 4B text translation

Use [Google TranslateGemma 4B IT](https://huggingface.co/google/translategemma-4b-it)
at revision `10042cb0e6e7fdce748996a71dc3dc432a4e0c89`. Accept the Gemma terms
and authenticate with `hf auth login`. Start in the repository root with Eole
installed, a BF16-capable NVIDIA GPU and space for the original checkpoint
and the converted weights. Keep these artifacts outside Git.

```bash
python -m pip install 'transformers>=5.25,<6'
export TG="$HOME/models/tg4"
hf download google/translategemma-4b-it --revision 10042cb0e6e7fdce748996a71dc3dc432a4e0c89 --local-dir "$TG/hf"
eole convert HF --model_dir "$TG/hf" --output "$TG/eole" --dtype bf16 --check-tensors
CUDA_VISIBLE_DEVICES=0 EOLE_TORCH_COMPILE=0 python -m recipes.translategemma.translate \
  --snapshot "$TG/hf" --eole "$TG/eole" --compare --report "$TG/parity.json"
```

Use a fresh output directory. The standard Gemma 3 converter loads the
multimodal checkpoint directly. Review its output for unconsumed or mismatched
tensors. This recipe exercises text translation only. The original snapshot
supplies the language template for both engines.

The check runs four short translations, one at a time, with greedy decoding and
a 128-token cap. It passes identical token IDs to each decoder, including one BOS,
and removes EOS or end-of-turn before comparison. The JSON includes prompt IDs,
continuation IDs, decoded text and the zero-based first difference (null for a
match). Empty or capped translations and token differences return a nonzero exit
status after writing the report. Investigate differences before comparing speed.
A greedy mismatch can reflect rounding. Matching examples alone do not measure
translation quality. Omit `--compare` for Eole only.

For your own text, call `prompt_ids(tokenizer, "en", "de", text)` and pass the
result as one row in `EoleTranslator.generate`. Use the original HF tokenizer
to decode the returned IDs. Limit the prompt plus output to 4096 tokens.

## Validation

`OMP_NUM_THREADS=2 python -m pytest tests/test_translategemma.py` includes an
offline CPU test with a tiny randomly initialized Gemma 3 model when Transformers
is installed. The full gated checkpoint and CUDA measurements require a separate run.
