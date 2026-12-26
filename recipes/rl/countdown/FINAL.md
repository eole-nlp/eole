# Countdown follow-up protocol

The first run with left-padded rollouts was inconclusive. This rerun
keeps the protocol fixed, including the same test puzzles and seeds.
It is a check of the reviewed implementation on previously evaluated
splits. The [first comparison](README.md) uses a different distribution.
Here we keep the original model, two demonstrations, notation warm-up,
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

**GRPO met the decision rule.** It led online filtered SFT by 6.53
percentage points on average. The 95% paired interval was +5.35 to +7.70
across questions and +4.13 to +9.12 across seeds and questions. Against
the shared start the lead was 45.27 points (question interval +43.17 to
+47.35, crossed interval +43.12 to +47.43). Each of the 14 runs processed
64,000 responses. See the [complete results](final-results.json).

| Method | Greedy | Sampled pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| Shared start | 2.55% | 2.20% | 15.20% |
| GRPO | 47.82% | 44.76% | 60.20% |
| Online filtered SFT | 41.28% | 34.75% | 57.87% |

| Seed | GRPO greedy | Filtered greedy | Difference (points) |
| --- | ---: | ---: | ---: |
| 101 | 47.85% | 39.00% | +8.85 |
| 202 | 47.50% | 41.15% | +6.35 |
| 303 | 48.10% | 43.70% | +4.40 |

On the 1,000 puzzles admitting a signed sum, GRPO averaged 86.70%
and filtered SFT 75.40%. On the other 1,000 puzzles, which require
multiplication or division, they averaged 8.93% and 7.17%. The first
subset accounts for 339 of the 392 extra greedy solves across seeds.
Both methods still struggle on the second subset.

### Development selection

Correct greedy answers out of 512, seed 71. The rule selected KL 0.04
and different learning rates. Filtered SFT's two rates at that KL
were separated by only two correct answers.

| Learning rate | KL | GRPO | Filtered SFT |
| --- | ---: | ---: | ---: |
| 2.5e-7 | 0 | 169 | 116 |
| 5e-7 | 0 | 176 | 186 |
| 2.5e-7 | 0.04 | 152 | **195** |
| 5e-7 | 0.04 | **220** | 193 |

### Operator use through training

Percent of sampled development responses, averaged over the three
seeds after the shared start. Multiplication fell sharply by batch 200
and partly recovered. Division stayed rare. These traces cannot isolate
the effect of KL because the data distribution changed as well.

| Method | Batch | Valid | Correct | `+` | `-` | `*` | `/` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | 0 | 51.86 | 2.05 | 32.03 | 72.36 | 41.60 | 24.80 |
| GRPO | 200 | 88.48 | 8.85 | 82.39 | 62.73 | 11.10 | 4.65 |
| GRPO | 400 | 88.22 | 15.56 | 80.92 | 66.05 | 15.49 | 4.56 |
| GRPO | 600 | 91.73 | 33.46 | 68.88 | 65.69 | 19.50 | 4.30 |
| GRPO | 800 | 94.69 | 34.80 | 65.07 | 60.51 | 25.78 | 3.42 |
| GRPO | 1000 | 92.71 | 40.59 | 64.23 | 64.26 | 27.05 | 2.93 |
| Filtered | 200 | 96.00 | 9.18 | 76.01 | 69.66 | 13.57 | 4.00 |
| Filtered | 400 | 96.06 | 10.22 | 87.50 | 62.08 | 12.17 | 2.38 |
| Filtered | 600 | 94.99 | 14.97 | 80.92 | 69.40 | 11.46 | 1.56 |
| Filtered | 800 | 96.81 | 24.74 | 79.49 | 55.66 | 17.90 | 1.50 |
| Filtered | 1000 | 97.92 | 32.68 | 65.82 | 59.83 | 28.87 | 1.73 |

## Reproduction

The [rerun](https://github.com/eole-nlp/eole/tree/f443e921d5c38249d3646093ce4cfec81e214616)
groups cached rollouts by prompt length and uses the base checkpoint's EOS.
It repeats the original splits and seeds with fresh training. The same
seed can give different samples across hardware or software versions.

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
