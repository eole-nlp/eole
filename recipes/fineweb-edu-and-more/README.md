# Pretrain a 350M hybrid language model on one GPU

[pretrain.yaml](pretrain.yaml) trains a decoder from scratch on FineWeb-Edu,
DCLM and Cosmopedia. The 20-layer backbone uses 15 Gated DeltaNet layers
and full attention every fourth layer. It has width 1,024 and a gated
feed-forward width of 3,584. Of the 352,260,464 trainable parameters,
50,331,648 are shared by the token embedding and output projection.

## Prepare the tokenizer and validation data

Start at the repository root with CUDA PyTorch and a BF16-capable GPU. Run
the remaining commands from the recipe directory so the relative paths resolve.

```bash
python -m pip install -e '.[train]' 'fla-core==0.6.2'
cd recipes/fineweb-edu-and-more
python prep_tokenizer_vocab.py
python packed_validation.py
```

The [setup script](prep_tokenizer_vocab.py) trains a 49,152-entry byte-level
BPE on the first 4,096 characters of 16,384 FineWeb-Edu documents, 8,192
DCLM documents and 4,096 Cosmopedia documents. Padding, unknown, EOS and BOS
use IDs 0 through 3 respectively. Training appends EOS without prepending BOS.

Keep `tokenizer.json` and `vocab.txt` with the run. The script reuses a local
tokenizer and exports its IDs in order. Move any older tokenizer aside before
first setup. The second command builds a local validation cache. Training also builds it if missing.

## Check the setup

Each command uses the full model, writes to a temporary directory and removes
the checkpoints on exit. Allow at least 6 GiB of temporary disk space plus
space for dataset and kernel caches.

| Command | What it checks |
| --- | --- |
| `python smoke.py` | Train two steps on short local text, restore the model and optimizer, run steps 3 and 4 and check all 40 residual RMSNorm weights. |
| `python smoke.py --full-length` | Repeat the local test with six microbatches of up to three 4,096-token sequences to check memory use. |
| `python smoke.py --stream` | Run 20 updates on the three real training streams with one microbatch per step, save at steps 10 and 20 and score all five packed sets. Requires network access. |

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
excluding validation. Use `python train.py` for both packing and validation. Running `eole train -c pretrain.yaml` directly processes individual rows and changes both metrics and the token budget.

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

## Evaluate and interpret a checkpoint

Run the following from the recipe directory with the original tokenizer.
This scores the saved weights on one GPU without taking an optimizer step.

```bash
python packed_validation.py --checkpoint model_fineweb_350m_49k/step_500
```

[Dataset revisions](prep_tokenizer_vocab.py) are pinned. The tokenizer and
training use the first contiguous half of each training source's shards.
Validation takes 64 groups of 8 FineWeb-Edu, 4 DCLM and 2 Cosmopedia documents
from the start of the second half. These are document weights. The numbers
of tokens vary with document length. Separate shards prevent reusing the same
rows but cannot rule out duplicate text across documents or datasets.

Keep `packed-validation.npz` with the run. It contains token IDs, so treat it
as corpus data. A change to the tokenizer, data configuration, seed or pinned
revisions requires moving the cache aside and rebuilding. Keep the same
context length when comparing runs. All sets score 4,096 targets per window
plus a final partial window, with the same one-token overlap as training.

| TensorBoard series | What is scored | Example PPL at step 30,000 |
| --- | --- | ---: |
| `valid/ppl` and `valid/mix/ppl` | Fixed shuffled mixture, 941,648 targets | 23.46 |
| `valid/fineweb_edu/ppl` | Same 512 FineWeb-Edu documents packed together | 22.85 |
| `valid/dclm/ppl` | Same 256 DCLM documents | 31.98 |
| `valid/cosmopedia/ppl` | Same 128 Cosmopedia documents | 9.59 |
| `valid/wikitext/ppl` | WikiText-2 raw train split, outside the mixture | 32.85 |

Use the mixture for checkpoint selection. It drives validation progress and
early stopping. The per-source passes change neighboring documents and window
boundaries. Averaging their perplexities cannot reconstruct the mixture score.
Each series also reports cross-entropy under `xent`.

In this example, after 1,966,080,000 training targets, the last ten updates
had training perplexity 22.16. Compare that moving sample with the fixed
mixture over several checkpoints. WikiText measures domain transfer. Its
earlier row-by-row score was 64.30 on the same weights. Grouping paragraphs
and subsections under each top-level heading, appending one EOS per article
and packing the articles gives the model much more context. Start a new
metric history when switching validation protocols.

## Continue with supervised fine-tuning

Keep the complete `step_N` directory together with the original
`tokenizer.json` and `vocab.txt` from the recipe. Follow [SFT.md](SFT.md)
to train on conversations, validate and generate from the resulting model.
The pretraining stream state is only needed to resume pretraining.

## Resume a saved run

From the same directory, choose a completed checkpoint. After the first save run

```bash
python train.py --resume model_fineweb_350m_49k/step_500
```

The step target is absolute. Resume restores model and optimizer state, the
dataset cursors, buffered tokens and target count. Use the original tokenizer,
configuration and library versions. Changes to upstream shards can affect
reproducibility. Earlier architectures have incompatible checkpoint shapes.

Each new step directory publishes versioned `recovery.json` alongside the
weights and optimizer. It contains buffered corpus tokens, so keep it private.
The worker checks the source order, weights, seed, pinned revisions and tokenizer
and restores Python, NumPy, CPU and active CUDA randomness after construction.
Keep the adjacent `step_N.stream.json` for pre-0.7.5 checkpoints. The recipe
still accepts those files but cannot restore fields absent from older versions.
Repeatability requires unchanged shards and deterministic kernels on the same hardware.

In the Python training API, `pipeline.resume(path)` restores the optimizer
and automatically resumes [indexed local text](../wmt17/README.md#resume-an-indexed-run).
Other loaders default to restarting data iteration. Use `pipeline.resume(path, mode="exact")` or
`training.resume_mode: exact` with `reset_optim: none` for a supported
single-worker cursor. Exact mode refuses legacy checkpoints, unindexed dynamic
iterators, distributed runs, moving averages and partial weights. To initialize
from weights with a fresh optimizer use `training.train_from` and
`reset_optim: all` with `train()`. Keep the original schedule horizon for
cosine decay. Callbacks should avoid consuming training RNG.

Run `python -m pytest tests/test_packed_resume.py` from the repository root
with the training dependencies installed to compare uninterrupted and resumed
CPU training with dropout across local Parquet shards.
