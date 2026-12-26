# Countdown with verifier-only feedback

See the [final study with matched KL penalties](FINAL.md) for a fresh three-number comparison with checkpoint diagnostics.

Can GRPO beat online filtered SFT when both receive the same number
of guesses and only a binary correctness signal? Countdown has many equivalent
answers, short completions and an exact verifier. See also the
[GSM8K comparison](../gsm/README.md) for word problems.

## Results

**GRPO met the decision rule on three-number puzzles.** Its greedy
accuracy exceeded online filtered SFT by 7.87 percentage points. The
95% paired interval was +6.57 to +9.15 points across questions and
+4.65 to +11.07 across seeds and questions. Against the shared start,
GRPO gained 35.68 points (question interval +33.67 to +37.72, crossed
interval +32.45 to +39.02). All six continuations completed the full
64,000-response budget. See the [seed scores and intervals](results.json).

| Three numbers | Greedy | Sampled pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| Shared start | 4.25% | 2.58% | 18.20% |
| GRPO | 39.93% | 38.27% | 41.20% |
| Online filtered SFT | 32.07% | 29.23% | 31.07% |

| Seed | GRPO greedy | Filtered greedy | Difference (points) |
| --- | ---: | ---: | ---: |
| 11 | 43.00% | 32.35% | +10.65 |
| 22 | 37.80% | 33.05% | +4.75 |
| 33 | 39.00% | 30.80% | +8.20 |

### What the models learned

Of 2,000 puzzles, 1,234 admit a signed sum. These account for 464 of
the 472 additional greedy solves by GRPO across three seeds. On the
766 puzzles requiring multiplication or division, GRPO solved 0, 8
and 0 by seed. Filtered SFT solved none. The shared start solved four.

Transfer was negligible. Across 3,000 greedy attempts on four-number
puzzles, GRPO solved one and filtered SFT solved three.

| Four numbers | Greedy | Sampled pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| Shared start | 0.00% | 0.03% | 0.20% |
| GRPO | 0.03% | 0.06% | 0.20% |
| Online filtered SFT | 0.10% | 0.13% | 0.27% |

## Comparison

* Start both methods from the same notation warm-up of Qwen3.5-0.8B-Base.
  Use the same 4,000 puzzles in the same order within each seed. The two
  policies sample independently as their weights change. Each generates
  16 responses per puzzle, 64,000 per run. Neither receives a solution
  for a training puzzle. Both prompts include two fixed worked examples.
* Each run processes 1,000 batches of four puzzles at a fixed 5e-7 rate,
  half the smallest rate in the GSM8K sweep. Use AdamW, BF16, temperature
  one, a 24-token limit, zero KL, no format bonus and one update per batch.
  GRPO uses standardized within-group rewards. Filtered SFT imitates the
  first correct sample per question. If the batch supplies no gradient,
  advance the schedule without updating weights or Adam moments.
* The primary outcome is greedy accuracy on 2,000 unseen three-number
  puzzles. Compare seeds 11, 22 and 33. Count a GRPO win only if it beats
  both the shared start and filtered SFT in each seed and both the
  question-only and crossed 95% paired bootstrap intervals are above zero.
  The crossed bootstrap resamples seeds and questions. Three seeds offer
  limited evidence about training variability.
* Test transfer on 1,000 unseen four-number puzzles. For each difficulty
  also sample eight answers on the first 500 test puzzles. Pass@1 is
  their average success rate. Pass@8 is the share with at least one
  success. The verifier can identify a correct answer among the eight.
  These secondary metrics do not determine the main claim.

## Puzzles and scoring

Sample distinct integers from 1 through 50, then combine random pairs
using addition, multiplication, positive difference or exact division.
Keep positive targets up to 500 that are absent from the inputs. This
construction guarantees solvability and defines a nonuniform difficulty
distribution. Discard the construction path. Never reuse an unordered set
of operands across the splits. The training reference is JSON containing
only the operands and target, consumed by the COUNTDOWN scorer.

An answer must be a single expression using each operand exactly once.
The parser recognizes decimal integer literals, parentheses and binary
`+`, `-`, `*` and `/` with standard precedence. It uses exact fractions
and allows negative and fractional intermediate results. Incorrect
expressions, repeated or missing operands, division by zero, additional
prose and bare targets earn zero. No generated code is executed.

## Selecting the shared start

Use a separate 500-puzzle probe with 16 samples each. A mixed group
contains both correct and incorrect answers. Only mixed groups supply
GRPO signal. Choose the most mixed groups before continuation training.

| Probe | Valid /8,000 | Correct /8,000 | Mixed /500 |
| --- | ---: | ---: | ---: |
| Raw base | 128 | 7 | 7 |
| Two-number warm-up, 100 steps | 0 | 0 | 0 |
| Two-number warm-up, 10 steps | 1,006 | 184 | 81 |
| Translate words into symbols, 40 steps | 995 | 106 | 43 |
| Arbitrary expressions, 40 steps | 4,228 | 210 | 156 |

The selected warm-up uses 320 examples with a wildcard target, `any`.
It teaches the response format with random expressions using the inputs,
without asking the model to hit a particular number. The notation checkpoint had the most mixed groups in the rerun.
The other warm-ups are excluded from both continuation runs.

## Reproduce

The [rerun](https://github.com/eole-nlp/eole/tree/f443e921d5c38249d3646093ce4cfec81e214616)
groups cached rollouts by prompt length and uses the base checkpoint's EOS.
It repeats the original splits and seeds with fresh training. The same
seed can give different samples across hardware or software versions.

Follow the [Qwen conversion instructions](../scheduling/README.md) through
`eole convert HF` with Qwen/Qwen3.5-0.8B-Base revision
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. From the repository root,
choose a fresh output directory and a BF16 GPU.

```bash
CUDA_VISIBLE_DEVICES=0 bash recipes/rl/countdown/experiment.sh /tmp/qwen-base /tmp/countdown
```

Set `PROBE_ALTERNATIVES=1` to include the three discarded probe variants.
The script runs sequentially. The rerun used independent jobs on
a 5090 (seeds 11 and 33) and a 4090 (seed 22), with Python 3.12,
PyTorch 2.16.0+cu132 and fla-core 0.6.2. The warm checkpoint evaluation
ran on the 4090. Hardware can affect sampling. Outputs include configs,
predictions, logs, weights and `results.json`. The script discards the
continuation optimizer states.
