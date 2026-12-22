# Pretrain a 350M hybrid language model on one GPU

[pretrain.yaml](pretrain.yaml) trains a decoder from scratch on FineWeb-Edu,
DCLM and Cosmopedia. Every fourth layer uses full attention. The other 12
layers use Gated DeltaNet. Only the tokenizer comes from Qwen3.8-27B.

This is an experimental pretraining recipe. The short checks below exercise
training, validation and checkpoint recovery. The full 106,812-step schedule
has not been validated.

## Prepare the tokenizer

Start at the repository root with CUDA PyTorch and a BF16-capable GPU. Run
the remaining commands from the recipe directory so the relative paths resolve.

```bash
python -m pip install -e '.[train]' 'fla-core==0.6.0'
cd recipes/fineweb-edu-and-more
python prep_tokenizer_vocab.py
```

The [setup script](prep_tokenizer_vocab.py) downloads only the
[pinned tokenizer](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/tokenizer.json),
checks its SHA-256 digest and writes `tokenizer.json` and `vocab.txt`.
For offline setup, supply the same file with `--tokenizer-json /path/to/tokenizer.json`.

The transform emits integer IDs directly. The vocabulary preserves all 248,077
tokenizer IDs and pads to 248,320 entries. EOS (248044) differs from padding
(248063) so the training loss includes the end of each document. Keep both
files with the recipe when resuming or moving a checkpoint.

The shared embedding and output projection account for 190,709,760 of the
349,710,296 parameters. This configuration is a baseline for comparing
tokenizers and backbone sizes.

## Check the setup

Each command uses the full model, writes to a temporary directory and removes
the checkpoints on exit. Allow at least 6 GiB of temporary disk space plus
space for dataset and kernel caches.

| Command | What it checks |
| --- | --- |
| `python smoke.py` | Train two steps on short local text, restore the model and optimizer, run steps 3 and 4 and check all 32 residual RMSNorm weights. |
| `python smoke.py --full-length` | Repeat the local test with 16 microbatches of 4,096 tokens per update to check memory use. |
| `python smoke.py --stream` | Run 20 updates on the three real training streams with one microbatch per step, save at steps 10 and 20 and validate on WikiText. Requires network access. |

The local tests need no network after setup. The streamed test reduces the
bucket sizes and warmup and reads the entire validation corpus, which can take
longer than the training steps. Its perplexity checks the validation path and
is too early to assess model quality.

## Run pretraining

```bash
eole train -c pretrain.yaml
```

Use a fresh `training.model_path`. The recipe uses BF16 parameters, AdamW,
cosine decay and 1,500 warmup steps. It validates every 1,000 updates and saves
every 5,000 updates, retaining the latest three checkpoints. Monitor training
in `tensorboard/fineweb_edu_and_more`.

| Source | Configuration | Document sampling weight |
| --- | --- | ---: |
| FineWeb-Edu | sample-100BT | 8 |
| DCLM baseline | Parquet mirror | 4 |
| SmolLM corpus | cosmopedia-v2 | 2 |
| WikiText | wikitext-2-raw-v1 | Validation only |

Eole streams the train split of each source, including WikiText for validation.
The training stream uses the main process to avoid an extra worker-level
stride over Hugging Face shards. Review dataset terms and check for benchmark
overlap before using the model for evaluation.

At 4,096 tokens per microbatch and 16 microbatches per update, the schedule
has a nominal budget of 7 billion tokens. Documents are truncated without
packing. Actual token counts depend on document lengths and batch utilization.
If memory runs short, reduce tokenizer `max_length`, `batch_size` and
`valid_batch_size` together. Keep `batch_size_multiple: 1`.

## Resume a saved run

From the same directory, choose an existing step and use the original config.

```python
from eole import TrainingPipeline

pipeline = TrainingPipeline.from_yaml("pretrain.yaml")
pipeline.resume("model_fineweb_edu_and_more_350m/step_5000")
```

The step target is absolute. Resume restores the model and optimizer. The
stream can replay examples because the checkpoint does not record an exact
position in the remote datasets. Checkpoints from the earlier 941M architecture
have incompatible shapes.

Gemma RMSNorm stores its initial scale as zero and applies `1 + weight`.
Ordinary RMSNorm stores one. Both start with unit effective scale. Initialization
does not repair invalid weights in an existing checkpoint.
