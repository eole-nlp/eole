# From a 350M base model to arithmetic SFT and GRPO

This experiment asks whether a partially pretrained hybrid decoder can learn
to solve unseen arithmetic problems with verifiable rewards. The starting
point is [step 30,000](../fineweb-edu-and-more/README.md) at 1,966,080,000
pretraining targets. The original weights stay fixed on disk.

## Results on the final checkpoints

SFT learned the response format. **This run did not establish an accuracy
gain from GRPO.** Counts below use greedy decoding, with no retries.

| Measure | Items | Base 30K | SFT 1,200 | GRPO 500 |
| --- | ---: | ---: | ---: | ---: |
| Synthetic format compliance | 600 | 0 | 600 | 600 |
| Synthetic exact answers | 600 | 0 | 33 | 28 |
| Arithmetic expressions | 500 | 0 | 27 | 24 |
| Coin stories | 100 | 0 | 6 | 4 |
| Addition | 100 | 0 | 5 | 3 |
| Subtraction | 100 | 0 | 6 | 6 |
| Multiplication | 100 | 0 | 2 | 2 |
| Exact division | 100 | 0 | 10 | 8 |
| Two-step expressions | 100 | 0 | 4 | 5 |
| GSM8K format compliance | 1,319 | 0 | 1,179 | 1,165 |
| GSM8K exact answers | 1,319 | 0 | 28 | 25 |

The five expression rows break down the arithmetic total. On the synthetic
set GRPO corrected two SFT errors and introduced seven errors. Accuracy
changed from 5.50% to 4.67% (−0.83 percentage points, paired 95% interval
−1.83 to +0.17, p = 0.180). The data do not establish a regression either.

Both tuned models wrote the expected expression before the first equals
sign on 599 of 600 problems. For example, both generated
`189 + 38 = 226` and repeated 226 on the answer line. The correct result is
227. A valid answer line and a correct setup are weak proxies for calculation.
For another run, try a separate small-operand curriculum with explicit carry
steps and reserve a new test set before training.

On GSM8K, GRPO lost three correct answers and gained none (p = 0.25).
This short, single-template curriculum provides little evidence of transfer
to general word problems.

## Experiment design

- Seed 743 generates disjoint problem sets. The curriculum starts with
  addition and subtraction, adds multiplication and exact division, then
  includes two-step expressions and a single coin-story template. The same
  arithmetic key cannot appear in both a single-operation expression and
  its story equivalent. Subexpressions of longer problems may recur.
- SFT trains on 38,400 worked solutions for 1,200 updates of 32 examples
  with learning rate 0.00002. Only completion tokens receive loss.
- Development uses 32 fresh problems per type. Types with at least two
  correct greedy answers qualify for GRPO. In this run addition and division
  qualified, giving a pool of 600 fresh prompts.
- GRPO uses 250 groups of eight samples, two updates per group, learning
  rate 0.000001, a 48-token generation cap and KL coefficient 0.02 against
  the frozen SFT checkpoint. Each sampled numeric answer earns one for exact
  equivalence, zero otherwise. The policy runs on a 5090 and the reference
  on a 4090.
- The primary comparison uses the final checkpoints on 600 fixed synthetic
  problems, 100 per type. The external check uses all 1,319 examples of
  [GSM8K test](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main).
  The external set was excluded from post-training. Pretraining overlap is unknown.
- Generation is greedy with a 48-token synthetic cap and 96-token GSM8K cap.
  Exact accuracy uses the [numeric verifier](README.md#verifiable-arithmetic-rewards)
  and accepts a bare number or a terminal marked number. Format compliance
  requires a valid marked number. Neither checks intermediate reasoning.
  The report pairs item IDs across stages and applies a two-sided exact
  McNemar test and a 20,000-resample paired percentile bootstrap. Intervals
  describe test-item variation for this run, excluding training-seed variation.

## Reproduce

Use the [hybrid recipe setup](../fineweb-edu-and-more/README.md) and its
original tokenizer and vocabulary. Run from that directory with an empty
output directory. Allow roughly 30 GiB for retained checkpoints. Set
`BASE_CHECKPOINT` to your own step directory. Exact replication requires
the same files, software and hardware. The original model shard SHA-256
was `7e99aa1bd8e848daf0ed43167dbb59c96066dfee1b74314ec12d3a0469acaccc`.
No model weights are distributed here.

```bash
export BASE_DIR="$PWD"
export BASE_CHECKPOINT="$PWD/model_fineweb_350m_49k/step_30000"
D="$PWD/math-demo"
python ../rl/demo_data.py "$D"
evaluate_math() {
    for split in test gsm; do
        CUDA_VISIBLE_DEVICES=1 python ../rl/demo_eval.py "$D" "$1" "$2" "$split" || return 1
    done
}
evaluate_math "$BASE_CHECKPOINT" base
CUDA_VISIBLE_DEVICES=0 eole train -c "$D/sft.yaml"
export BASE_CHECKPOINT="$D/sft/step_1200"
CUDA_VISIBLE_DEVICES=0 python ../rl/demo_eval.py "$D" "$BASE_CHECKPOINT" sft dev
python ../rl/demo_select.py "$D"
evaluate_math "$BASE_CHECKPOINT" sft
CUDA_VISIBLE_DEVICES=0,1 eole train -c "$D/selected.yaml"
evaluate_math "$D/grpo/step_500" grpo
python ../rl/demo_report.py "$D" > "$D/results.json"
```

For a single GPU remove `rl_reference_device` in the generated configuration
and set the evaluation device to 0. The selector stops if no task qualifies.
Keep per-item JSONL predictions with the report to inspect errors.
