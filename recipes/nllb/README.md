# NLLB encoder-decoder translation baseline

Run from `recipes/nllb`. This example uses English to German and the
[facebook/nllb-200-1.3B](https://huggingface.co/facebook/nllb-200-1.3B)
checkpoint. For training from scratch see the
[English–German Transformer tutorial](../wmt17/README.md).

Download one snapshot for both conversion and comparison. Reconvert older
checkpoints to pick up the M2M100 position offset and local tokenizer assets.

```bash
hf download facebook/nllb-200-1.3B \
  --revision b0de46b488af0cf31749cd8da5ed3171e11b2309 --local-dir ./hf
printf '%s\n' 'Hello' 'What is the weather like in Tahiti?' > test.en
```

Choose either route. Both examples use GPU 0 and write German text to
`test.de`. For CPU prediction set `gpu_ranks: []` in the YAML.

## Hugging Face tokenizer

```bash
eole convert HF --model_dir ./hf --output ./nllb-1.3b-hf --dtype fp32 --check-tensors
eole predict -c inference-hf.yaml
```

The source-only `nllb_tokenize` transform reads the converted tokenizer,
replaces its legacy post-processor and reserves space for the source language
and EOS during truncation. Change `src_lang` and `tgt_lang` together for
another direction. The default source limit is 1024 tokens.

## SentencePiece through OpenNMT tokenizer

```bash
eole convert HF --model_dir ./hf --output ./nllb-1.3b-onmt --tokenizer onmt --dtype fp32 --check-tensors
eole predict -c inference-pyonmttok.yaml
```

Set `src_prefix` and `tgt_prefix` to the language codes. Keep the source
suffix `</s>`. Use inputs fitting the 1024-token context including both
special tokens. This route does not truncate to the HF limit.

## Check against Transformers

Install Transformers and SentencePiece. Run the command for each converted
directory you have. Use `--device cpu` for a CPU comparison.

```bash
python parity.py --hf-dir ./hf --config inference-hf.yaml --device cuda
python parity.py --hf-dir ./hf --config inference-pyonmttok.yaml --device cuda
```

The check compares the actual padded encoder IDs and lengths, verifies the
decoder start and forced language prefix, then compares greedy FP32 text
against Transformers. The two models load sequentially. The default limit
is 64 new tokens including the language token. Use a short file with one
nonempty sentence per line. A mismatch exits nonzero. The JSON summary
reports one-based lines with different text. For example, the expected
encoder IDs for `Hello` are `[256047, 94124, 2]` and the decoder begins with
`[2, 256042]`. The regular prediction YAML uses beam search, so compare
greedy outputs through the check above.
