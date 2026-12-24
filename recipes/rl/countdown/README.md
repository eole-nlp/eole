# Countdown with verifier-only feedback

Can GRPO beat online filtered SFT when both receive the same number
of guesses and only a binary correctness signal? The companion
[GSM8K experiment](../gsm/README.md) found no clear advantage. Countdown
has many equivalent answers, short completions and an exact verifier.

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
| Two-number warm-up, 100 steps | 1,608 | 534 | 51 |
| Two-number warm-up, 10 steps | 310 | 50 | 25 |
| Translate words into symbols, 40 steps | 72 | 0 | 0 |
| Arbitrary expressions, 40 steps | 5,620 | 249 | 188 |

The selected warm-up uses 320 examples with a wildcard target, `any`.
It teaches the response format with random expressions using the inputs,
without asking the model to hit a particular number. The two-number
warm-up produced more correct samples overall but concentrated them on
fewer questions. It is excluded from both continuation runs.

## Reproduce

Follow the [Qwen conversion instructions](../scheduling/README.md) through
`eole convert HF` with Qwen/Qwen3.5-0.8B-Base revision
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. From the repository root,
choose a fresh output directory and a BF16 GPU.

```bash
CUDA_VISIBLE_DEVICES=0 bash recipes/rl/countdown/experiment.sh /tmp/qwen-base /tmp/countdown
```

Set `PROBE_ALTERNATIVES=1` to include the three discarded probe variants.
The script runs sequentially. The original run used independent jobs on
a 5090 (seeds 11 and 33) and a 4090 (seed 22), with Python 3.12,
PyTorch 2.16.0+cu132 and fla-core 0.6.2. The warm checkpoint evaluation
ran on the 4090. Hardware can affect sampling. Outputs include configs,
predictions, logs, weights and `results.json`. The script discards the
continuation optimizer states.
