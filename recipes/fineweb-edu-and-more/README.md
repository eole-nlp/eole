# Pretrain a 350M hybrid language model on one GPU

[pretrain.yaml](pretrain.yaml) trains a decoder from scratch on FineWeb-Edu,
DCLM and Cosmopedia. The 20-layer backbone uses 15 Gated DeltaNet layers
and full attention every fourth layer. It has width 1,024 and a gated
feed-forward width of 3,584. Of the 352,260,464 trainable parameters,
50,331,648 are shared by the token embedding and output projection.

## Prepare the tokenizer

Start at the repository root with CUDA PyTorch and a BF16-capable GPU. Run
the remaining commands from the recipe directory so the relative paths resolve.

```bash
python -m pip install -e '.[train]' 'fla-core==0.6.0'
cd recipes/fineweb-edu-and-more
python prep_tokenizer_vocab.py
```

The [setup script](prep_tokenizer_vocab.py) trains a 49,152-entry byte-level
BPE on the first 4,096 characters of 16,384 FineWeb-Edu documents, 8,192
DCLM documents and 4,096 Cosmopedia documents. Padding, unknown, EOS and BOS
use IDs 0 through 3 respectively. Training appends EOS without prepending BOS.

Keep `tokenizer.json` and `vocab.txt` with the run. The script reuses a local
tokenizer and exports its IDs in order. Move any older tokenizer aside before
first setup. Retraining from changing remote datasets may produce different IDs.

## Check the setup

Each command uses the full model, writes to a temporary directory and removes
the checkpoints on exit. Allow at least 6 GiB of temporary disk space plus
space for dataset and kernel caches.

| Command | What it checks |
| --- | --- |
| `python smoke.py` | Train two steps on short local text, restore the model and optimizer, run steps 3 and 4 and check all 40 residual RMSNorm weights. |
| `python smoke.py --full-length` | Repeat the local test with six microbatches of up to three 4,096-token sequences to check memory use. |
| `python smoke.py --stream` | Run 20 updates on the three real training streams with one microbatch per step, save at steps 10 and 20 and validate on WikiText. Requires network access. |

The local tests need no network after setup. The streamed test reduces the
bucket sizes and warmup and reads the entire validation corpus, which can take
longer than the training steps. Its perplexity checks the validation path and
is too early to assess model quality.

See the [training benchmark](../../benchmarks/training/README.md) for a fixed-workload throughput and checkpoint test.

## Run pretraining

```bash
python train.py
```

Use a fresh model directory. The [training script](train.py) supplies packed
batches to Eole on one GPU. Each group of 14 documents is shuffled before
tokenization. Documents can span windows, and attention can cross EOS within
a window. The final target of each window becomes the next input. This avoids
losing or double-counting predictions at window boundaries.

Each microbatch holds up to three independent 4,096-token sequences. A full
update accumulates five groups of three sequences and a final single sequence.
That keeps the effective batch at 65,536 targets even though three does not
divide sixteen. If memory is tight, set `batch_size` to 8,192 and `accum_count`
to `[8]` while keeping the context length at 4,096.

There are 106,811 full updates. The last update uses eight 4,096-token windows
and one of 1,536 targets. This gives exactly 7,000,000,000 training targets,
excluding validation. The plain Eole CLI does not use this packing iterator.

AdamW runs in BF16 with 1,500 warmup updates and cosine decay. The run saves
every 500 updates, retains three checkpoints and validates every 1,000 updates.
Allow space for four checkpoints during rotation (about 11 GiB), plus caches.
Monitor `tensorboard/fineweb_edu_and_more` and the target count in the log.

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

For supervised fine-tuning from a completed checkpoint, see [SFT.md](SFT.md).

## Resume a saved run

From the same directory, choose a completed checkpoint and keep its adjacent
`step_N.stream.json` file. For example, after the first save run

```bash
python train.py --resume model_fineweb_350m_49k/step_500
```

The step target is absolute. Resume restores model and optimizer state, the
dataset cursors, buffered tokens and target count. Use the original tokenizer,
configuration and library versions. Changes to upstream shards can affect
reproducibility. Earlier architectures have incompatible checkpoint shapes.

New stream checkpoints also store the Python, NumPy, PyTorch CPU and active
CUDA random states. The first batch restores them after model initialization.
Older sidecars still load but cannot restore missing random states. The loader
checks source order, weights and seed for new sidecars. Repeatability requires
unchanged source shards and deterministic kernels on the same hardware.
Run `python -m pytest tests/test_packed_resume.py` from the repository root
with the training dependencies installed to compare uninterrupted and resumed
CPU training with dropout across local Parquet shards.
