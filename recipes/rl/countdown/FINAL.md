# Countdown follow-up protocol

Fixed before the new runs. The [first comparison](README.md) found a
near tie and a loss of multiplication and division. This is one final
test of the methods, using only three operands. No transfer or gold SFT
arm. We keep the original model, two demonstrations, notation warm-up,
verifier, batch size, sampling and 1,000-batch budget.

**Decision rule.** Use only greedy accuracy at batch 1,000 on 2,000 new
test puzzles. Claim a GRPO win only if GRPO beats both online filtered SFT
and the shared start on all three seeds and the lower bounds of both
95% paired bootstrap intervals (questions only and crossed seeds and
questions, 10,000 draws each) exceed zero for each comparison. Report
the reverse outcome for filtered SFT under the same rule. Otherwise the
comparison is inconclusive. Three seeds limit uncertainty estimates.
Intermediate results, operator usage and sampling metrics cannot change
the decision.

**Data.** Draw fresh disjoint unordered triples using seed 250684.
Exclude every prior three-number split, demonstrations and notation
warm-up triples. Keep 4,000 training, 512 development and 2,000 test
puzzles. Within each split, half admit a signed sum and half require
multiplication or division. Keep the same generator and verifier. This
changes the population, so absolute scores cannot be compared directly
with the first benchmark.

**Selection.** On seed 71 run the same four configurations per method:
learning rates 2.5e-7 and 5e-7 crossed with KL coefficients 0 and 0.04.
For each KL value independently choose each method's best rate by final
greedy development accuracy. Pick the shared KL value maximizing the sum
of these two scores. Break ties toward smaller settings. Publish the
whole grid. The common KL value prevents a difference in regularization
from deciding the comparison. Both methods use the frozen shared start
and the same per-response mean sampled KL penalty on all rollouts,
including unsuccessful samples. Test only after the selection is locked.

**Final runs.** Restart each selected configuration from the shared start
on seeds 101, 202 and 303, pairing GPU and training order within seed.
Save checkpoints every 200 batches. Track the fraction of samples
containing each operator (an expression can count toward several), plus
validity and correctness on the same 128 development puzzles with eight
draws each at step zero and every checkpoint. Report sampled pass@1
and pass@8 on 500 held-out puzzles as secondary outcomes. Do not select
an earlier checkpoint or rerun a losing seed.

## Final results

**Inconclusive under the [rule fixed before training](https://github.com/eole-nlp/eole/blob/1ecd220/recipes/rl/countdown/FINAL.md).**
GRPO won two seeds and had a 6.12 percentage point mean lead. The
question-only 95% interval was +5.00 to +7.23 points. Resampling paired
seeds as well as questions widened it to −1.05 to +16.95. Neither method
met the all-seeds rule. Three runs give limited information on stability.

| Method | Greedy / 2,000 | Pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| Shared start | 2.55% | 2.95% | 19.40% |
| GRPO | 45.32% | 42.65% | 59.47% |
| Online filtered SFT | 39.20% | 35.45% | 61.07% |

The sampled columns use eight draws on each of 500 test questions.
Pass@1 is the fraction of correct draws. Pass@8 counts questions with
at least one correct draw. On this task a verifier can select a success.

| Seed | GRPO greedy | Filtered SFT greedy | Difference in points |
| --- | ---: | ---: | ---: |
| 101 | 43.80% | 44.95% | −1.15 |
| 202 | 46.75% | 44.55% | +2.20 |
| 303 | 45.40% | 28.10% | +17.30 |

Seed 303 contributed 346 of the net 367 additional correct greedy answers
for GRPO. Its filtered SFT checkpoint still achieved 60.00% pass@8.
The two methods differed most on the 1,000 signed-sum puzzles. GRPO
solved 82.13% and filtered SFT solved 69.17%. On the 1,000 requiring
multiplication or division, GRPO solved 8.50% and filtered SFT solved
9.23%. All three pairs used the same training inputs within each seed.
Seeds 101 and 303 ran on the 5090 and seed 202 on the 4090.

### Development selection

| Rate | KL weight | GRPO correct / 512 | Filtered SFT correct / 512 |
| --- | ---: | ---: | ---: |
| 2.5e-7 | 0 | 184 | 109 |
| 2.5e-7 | 0.04 | 58 | 74 |
| 5e-7 | 0 | 150 | 154 |
| **5e-7** | **0.04** | **204** | **217** |

Both methods independently preferred the same configuration. At 5e-7,
multiplication appeared in roughly 34% of greedy development responses
for both methods with KL and none without it. At 2.5e-7, both methods
scored lower with KL. Each tuning cell used one seed. The two rates
and KL weights were crossed on different GPUs, with both methods in a
given cell on the same GPU. These observations cannot isolate a causal
effect of KL on final test performance.

### Operator use through training

The table shows mean shares of sampled development responses. Operators
can co-occur. Multiplication dropped sharply by step 200 then recovered
in both arms. Division stayed rare. In 6,000 greedy test responses per
method, GRPO used division zero times and filtered SFT used it twice.

| Method | Step | `+` | `-` | `*` | `/` | Valid | Correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared start | 0 | 33.59% | 69.04% | 37.89% | 30.18% | 67.97% | 2.73% |
| GRPO | 200 | 81.97% | 65.30% | 11.69% | 6.84% | 91.76% | 8.46% |
| GRPO | 400 | 79.79% | 65.01% | 17.42% | 6.25% | 91.54% | 7.49% |
| GRPO | 600 | 71.09% | 58.63% | 17.19% | 4.82% | 93.33% | 25.29% |
| GRPO | 800 | 66.63% | 57.45% | 24.87% | 3.65% | 96.52% | 35.55% |
| GRPO | 1,000 | 61.33% | 65.46% | 26.33% | 2.93% | 96.22% | 38.77% |
| Filtered SFT | 200 | 87.63% | 66.63% | 5.18% | 2.25% | 98.44% | 10.55% |
| Filtered SFT | 400 | 86.59% | 67.51% | 14.06% | 2.31% | 97.14% | 9.96% |
| Filtered SFT | 600 | 82.68% | 65.98% | 20.05% | 1.86% | 96.58% | 17.15% |
| Filtered SFT | 800 | 74.61% | 59.64% | 27.90% | 2.34% | 98.73% | 26.24% |
| Filtered SFT | 1,000 | 68.13% | 62.24% | 32.45% | 1.40% | 97.85% | 30.40% |

## Reproduction

The [recorded run](https://github.com/eole-nlp/eole/tree/5ba0b4c2184850a8030bd71b8113494ffca6e42c) used left-padded rollout
batches. Current training groups equal-length prompts together to keep
token positions independent of neighboring prompts. This changes sampling
order, so the same seed can produce different results.

Use the output directory from the [original experiment](README.md).
The follow-up reuses the notation checkpoint and existing split manifests.
Do not move that directory during the run. From the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 python recipes/rl/countdown/followup.py /tmp/countdown-final /tmp/countdown
```

The first argument is a new output directory. The script runs both
sets of jobs sequentially on the visible GPU. Completed stages can be
reused with the same arguments. Use a new directory if the protocol
changes. Allow at least 100 GiB beyond the original experiment. Training
keeps model weights and discards continuation optimizer states on
completion. The recorded experiment runs the two job sets in parallel
on a 5090 and a 4090, keeping paired runs on the same device.

The filtered objective averages the imitation loss over accepted
responses only. For both objectives the KL term averages over **all**
responses and then scales by the shared coefficient. For each token we
use `exp(delta) - 1 - delta`, where `delta` is the frozen reference log
probability minus the current policy log probability. Padding is excluded.
Responses have equal weight regardless of token count. With KL enabled,
even an all-incorrect batch can produce a gradient.

Each checkpoint diagnostic contains 1,024 samples. Operator shares count
literal symbols anywhere in the output, including invalid attempts.
Validity requires a parsable expression with exactly the provided numbers.
Only a correct final value earns reward. The output `results.json` contains
the development grid, selected settings, operator traces, seed-level
test results, paired intervals and decision.
