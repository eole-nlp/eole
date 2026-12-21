# Pretrain a 350M hybrid language model on FineWeb-Edu and more

[pretrain.yaml](pretrain.yaml) trains a decoder from scratch on one BF16-capable
CUDA GPU. Every fourth layer uses full attention. The other 12 layers use
Gated DeltaNet. The model shares input and output embeddings and has
349,710,296 trainable parameters. Only the tokenizer comes from Qwen3.8-27B.

## Run a short check first

Start at the repository root with CUDA PyTorch. Install the training extras
and FLA kernels for Gated DeltaNet.

```bash
python -m pip install -e '.[train]' 'fla-core==0.6.0'
cd recipes/fineweb-edu-and-more
python prep_tokenizer_vocab.py --vocab-size 248320
python smoke.py
```

The smoke test uses the full model and a few lines of local text. It runs two
optimizer steps, checks all 32 residual RMSNorm weights in the checkpoint,
and removes its temporary directory. Allow 4 GB of temporary disk space.
Run `python smoke.py --full-length` to check memory on long local documents
with the same token limit and gradient accumulation as pretraining. Both
modes report peak PyTorch GPU allocations. On a single RTX 5090 with
PyTorch 2.15 and fla-core 0.6.0, the full-length check peaked at 17.74 GiB
allocated by PyTorch. Total device memory use can be higher.

For offline use, add `--tokenizer-json /path/to/tokenizer.json` to the vocabulary
command and replace `huggingface_model` with `path: /path/to/tokenizer.json`
under `transforms_configs.huggingface_tokenize`. Use the same file for both.
The transform supplies integer IDs directly. The vocabulary preserves 248,077
tokenizer entries and fills unused slots up to 248,320. Keep EOS (248044)
separate from padding (248063) so the loss includes the end of each document.

## Stream the training mix

Run `eole train -c pretrain.yaml` from this directory. The datasets library
streams the train split of each source and may cache metadata. Check source
terms and filter benchmark overlaps before using the model for evaluation.

| Source | Configuration | Document sampling weight |
| --- | --- | ---: |
| FineWeb-Edu | sample-100BT | 8 |
| DCLM baseline | Parquet mirror | 4 |
| SmolLM corpus | cosmopedia-v2 | 2 |
| WikiText | wikitext-2-raw-v1 | Validation only |

For a shorter streaming trial, copy the YAML, choose a fresh `model_path`,
change FineWeb-Edu to `sample-10BT`, and set `train_steps: 20`,
`warmup_steps: 2`, `accum_count: [1]` and top-level `report_every: 1`.
Reduce the initial bucket size for a faster first batch. Validation reads the
WikiText train split at every validation interval.

The full schedule uses BF16 parameters, AdamW, cosine decay and 1,500 warmup
steps. At 4,096 tokens per microbatch and 16 microbatches per update, 106,812
steps give a nominal budget of 7 billion tokens. Documents are truncated
without packing. Monitor actual token counts because batch sizes vary.
If memory runs short, lower tokenizer `max_length`, `batch_size` and
`valid_batch_size` together. Keep `batch_size_multiple: 1`. The default
retention is three checkpoints. Use a fresh directory for this model because
weights from the earlier 941M architecture have different shapes.

## Initialization and resume

The model uses Gemma RMSNorm, including query and key normalization.
Its stored weight starts at zero because the forward pass multiplies by
`1 + weight`. Ordinary RMSNorm starts at one. Both give a unit scale.
Eole's normal and Xavier initializers leave these one-dimensional weights
alone. Loading a checkpoint restores the learned scales. A checkpoint that
already contains invalid weights needs a fresh start or an earlier good save.

## Experimental math stage

Keep [rl_math.yaml](rl_math.yaml) and [the reward scorer](math_verify_scorer.py)
as a draft. **Do not use this stage for training yet.** The proposed experiment
uses REINFORCE on OpenR1 math problems with a frozen reference model. It
requires a fresh optimizer and both checkpoint paths set to the same pretraining step.

Three issues need verification or changes in decoder-only RL before running it.

- The paired training batch includes the answer in the decoder input. Rollouts
  must see only the prompt, with the reference kept separately for scoring.
- Policy and reference log probabilities must condition on the prompt and
  preceding generated tokens. The current trainer passes the sampled sequence
  alone for decoder-only models.
- The configured HF tokenizer does not apply `src_suffix`. Include the answer
  instruction before tokenization and check decoded examples.

The scorer compares extracted answer strings and decimal values. It cannot
establish symbolic equivalence, and its last-number fallback can reward an
intermediate calculation.
