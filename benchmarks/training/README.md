# Packed language model training benchmark

Measure the [352M hybrid](../../recipes/fineweb-edu-and-more/README.md) with
a fixed number of next-token predictions per optimizer update. Each run starts
from fresh weights, saves to a temporary directory next to the report, restores
the model and optimizer, and runs another update. Allow at least 3 GiB of
temporary space. Use a fresh output filename for every run.

## Run

Install the recipe's training dependencies and prepare its tokenizer once.
Run from the repository root with a BF16-capable CUDA GPU. To reuse saved
assets, pass `--assets` pointing to the directory containing `tokenizer.json`
and `vocab.txt`. The benchmark itself needs no network access.

```bash
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0 python benchmarks/training/run.py --output single.json
```

For a quick pipeline check, add `--length 128 --sequences 4 --warmup 1 --steps 2`.
For a memory sweep, try `--microbatch 2` and `--microbatch 3` in fresh processes.
This is the maximum number of sequences per GPU per forward pass. Accumulation
adapts and the final microbatch can be smaller. A skipped update invalidates
the run.

## Two-GPU strong scaling

Use idle GPUs on one host. First measure the faster GPU alone. Then keep the
same tokenizer, batch settings, software stack and inputs.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  benchmarks/training/run.py --baseline single.json --output pair.json
```

Each data-parallel rank gets disjoint windows from the same global update.
The default 16 sequences divide into eight per GPU. Only rank zero validates
and writes the report. Speedup is aggregate targets/s divided by single-GPU
targets/s. Efficiency is speedup divided by GPU count. On mixed cards always
name the baseline GPU when reporting these values.

## What the JSON measures

- The default inputs are the local `tests/data/src-train.txt` and
  `src-val.txt` fixtures. Override them with `--train` and `--valid` UTF-8
  files. Training cycles through nonempty lines with EOS delimiters. These
  fixtures exercise throughput and loss reporting. They cannot establish
  generalization or remote streaming speed.
- Each rank records `prepare_s` for loading the tokenizer and vocabulary,
  reading the training file and encoding it into memory. The timed interval
  includes window construction and synchronized host-to-device transfer.
  `input_s` isolates that part of each update. It excludes preprocessing.
- Four warmup updates precede ten measured updates of 16 × 4,096 non-padding
  targets. The summary counts global targets once and uses the slowest rank's
  elapsed time. The median uses the slowest rank per update. Peak PyTorch
  allocated and reserved bytes are reset after warmup and sampled before save.
- `save_s` covers the final checkpoint and worker teardown. `resume_s` covers
  worker initialization and checkpoint loading up to the first requested batch
  in the same process. Both include synchronization across ranks.
- Rank zero records validation cross-entropy in nats per target after warmup
  and after the resumed update, paired with cumulative training targets.
  Neither validation nor checkpoint I/O enters the timed training interval.
- Compare runs using the recorded input, recipe, tokenizer and script hashes,
  software versions and GPU names. Keep the same tokenizer files across runs.
  Expect timing variation and small numerical differences between CUDA runs.

## Example measurements

One RTX 4090, PyTorch 2.15.0+cu132, fla-core 0.6.0 and the default local
fixtures. Each row represents a fresh process and 655,360 timed targets.
The 49,152-entry tokenizer had SHA-256
`f1a9c3df4a551398833f5fc0e25bd1874ad483e852c8e339179f4e1074428bed`.

| Sequences per microbatch | Targets/s | Mean update (s) | Peak allocated / reserved (GiB) | Save / restore (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 27,066 | 2.421 | 9.85 / 10.10 | 1.87 / 1.60 |
| 1 | 26,212 | 2.500 | 9.85 / 10.10 | 1.80 / 1.65 |
| 2 | 27,004 | 2.427 | 16.30 / 17.50 | 1.77 / 1.60 |

Two sequences used about 6.45 GiB more allocated memory. The throughput
fell within the range of the two single-sequence runs. Start with one
sequence on this card and repeat measurements before increasing it.
