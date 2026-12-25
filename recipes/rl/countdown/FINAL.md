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
