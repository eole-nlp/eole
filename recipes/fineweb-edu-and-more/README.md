# Pretrain a 941M hybrid language model on FineWeb-Edu and more

[pretrain.yaml](pretrain.yaml) trains a decoder from scratch on one BF16-capable
CUDA GPU. Every fourth layer uses full attention. The other 12 layers use
Gated DeltaNet. The model shares input and output embeddings and has
941,238,120 trainable parameters. Only the tokenizer comes from Qwen3.8-27B.

## Run a short check first

Install this checkout with the training extras so the local RMSNorm fix is
active. Start at the repository root in an environment with CUDA PyTorch
and the dependencies for Eole's Gated DeltaNet implementation.

```bash
python -m pip install -e '.[train]'
cd recipes/fineweb-edu-and-more
python prep_tokenizer_vocab.py --vocab-size 248320
python smoke.py
```

The smoke test uses the full model and a few lines of local text. It runs two
optimizer steps, checks all 32 residual RMSNorm weights in the checkpoint,
and removes its temporary directory. Allow about 8 GB of temporary disk space.
It exercises short sequences only. Longer documents require more GPU memory.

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
steps. At 4,096 tokens per microbatch and 64 microbatches per update, 381,470
steps give a nominal budget of 100 billion tokens. Documents are truncated
without packing. Monitor actual token counts because batch sizes vary.
If memory runs short, lower tokenizer `max_length`, `batch_size` and
`valid_batch_size` together. Keep `batch_size_multiple: 1`. The default
retention of 20 checkpoints can consume around 150 GB including optimizer state.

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
