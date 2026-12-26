# Comparing GRPO with supervised training on GSM8K

See also [Countdown](../countdown/README.md) for the follow-up with only verifier feedback.

Does learning from both correct and incorrect answers help more than
imitating a correct sample? We compare **GRPO** with **online filtered SFT**
using the same number of sampled answers, then compare both with **gold SFT**
using human solution annotations. All three start from the same
Qwen3.5-0.8B-Base checkpoint after supervised warm-up.

## Results

**GRPO improved over the warm checkpoint. Its advantage over online
filtered SFT was inconclusive.** GRPO led filtered SFT on all three seeds,
but the crossed 95% interval includes zero. Gold SFT had the highest
greedy accuracy on both datasets and the highest GSM8K pass@8. GRPO
had the highest sampled pass@1. See the [complete results](results.json).

| Method | GSM8K greedy | SVAMP greedy | GSM8K sampled pass@1 | GSM8K pass@8 |
| --- | ---: | ---: | ---: | ---: |
| Shared start | 25.40% | 29.30% | 14.94% | 41.41% |
| GRPO | 36.72% | 30.07% | 40.23% | 55.73% |
| Online filtered SFT | 35.46% | 33.87% | 39.10% | 55.73% |
| Gold SFT | 41.90% | 39.93% | 28.16% | 61.46% |

Greedy GSM8K accuracy by seed:

| Seed | GRPO | Online filtered SFT | Gold SFT |
| --- | ---: | ---: | ---: |
| 11 | 37.00% | 36.85% | 42.30% |
| 22 | 35.41% | 34.57% | 42.00% |
| 33 | 37.76% | 34.95% | 41.39% |

Paired differences in percentage points on greedy GSM8K:

| GRPO minus | Mean | Question 95% interval | Crossed 95% interval |
| --- | ---: | ---: | ---: |
| Shared start | +11.32 | +9.33 to +13.34 | +8.92 to +13.67 |
| Online filtered SFT | +1.26 | 0.00 to +2.50 | −0.86 to +3.36 |
| Gold SFT | −5.18 | −6.80 to −3.59 | −7.43 to −2.86 |

### Learning-rate selection

Greedy accuracy on 256 development questions, seed 7. All three methods
selected the smallest rate tested. The grid leaves open whether smaller
rates would improve the results.

| Method | 1e-6 | 2e-6 | 5e-6 | 1e-5 |
| --- | ---: | ---: | ---: | ---: |
| GRPO | 41.80% | 40.23% | 19.53% | 1.17% |
| Online filtered SFT | 39.45% | 35.16% | 0.78% | 0.00% |
| Gold SFT | 46.09% | 45.31% | 39.84% | 29.69% |

### Execution

The rerun trained a fresh shared checkpoint separately from the pilot.
It used Python 3.12, PyTorch 2.16.0+cu132 and fla-core 0.6.2. The RTX
5090 ran warm-up, GRPO tuning and both verifier-based methods on seeds
11 and 33. The RTX 4090 ran the other sweeps, all gold runs, both
verifier-based methods on seed 22 and warm evaluation. Both cards ran
independently. The training files matched within each seed. The logs
confirm 1,600 gold examples or 12,800 sampled responses per continuation.

## How to interpret this experiment

The primary comparison is greedy accuracy on all 1,319 GSM8K test questions.
We count a GRPO win against online filtered SFT only if it also improves
over the warm start, both paired differences are positive in all three seeds
and both 95% intervals exclude zero on the positive side. A claim about
beating gold SFT requires the same evidence against that control too.

We report per-seed scores and paired bootstrap intervals from 10,000 draws.
The question interval resamples questions after averaging over seeds.
The crossed interval resamples both seeds and questions, pairing the same
seed and question across methods. Three seeds give limited information on
training variance. Both intervals are descriptive and share a single warm
checkpoint. Prior pilot experiments evaluated a subset of this test set
with different prompts. This is a follow-up benchmark.

We also report greedy transfer to all 1,000 SVAMP questions and sampled
GSM8K performance on 128 fixed questions (seed 741). Pass@1 is the average
fraction correct over eight draws per question. Pass@8 is the fraction
with at least one correct draw. It measures coverage with an oracle.
These secondary metrics do not determine the primary outcome.

## Protocol

1. Shuffle [GSM8K](https://huggingface.co/datasets/openai/gsm8k) training
   questions with calculator annotations using seed 740. Retain the equations
   and final number. Train on 3,000 examples for 375 steps at 1e-5 with batch
   size eight, completion-only loss, BF16 and seed 42. Reserve 32 for
   warm-up validation, then 256 for learning-rate selection.
2. Use the next 1,600 questions in each continuation, reshuffled per seed.
   Reset AdamW and process 400 batches of four. Gold SFT uses the annotated
   solutions. GRPO and online filtered SFT each sample eight responses per
   question from their current model, up to 160 tokens. Only exact final
   answer correctness enters the reward. A correct number does not verify
   the reasoning. Both methods have a 12,800-response budget per run.
3. GRPO uses standardized group rewards with one update per batch and zero
   KL penalty. Groups with constant reward give no policy gradient. Online
   filtered SFT uses the first correct sample per question, averages token
   loss within each selected response and weights selected responses equally.
   Empty batches advance the schedule without applying Adam momentum or
   weight decay. This matches prompt budgets. Training time can differ.
4. Tune each method independently at 1e-6, 2e-6, 5e-6 and 1e-5 with seed 7.
   Select the highest greedy development accuracy, breaking ties in favor
   of the smaller rate. Retrain from warm with seeds 11, 22 and 33. Evaluate
   without demonstrations using the same prompt format across conditions.
   Score the first response up to a new user turn using Eole's exact MATH
   parser. Sampling uses the full distribution at temperature one.
   [SVAMP](https://github.com/arkilpatel/SVAMP) is used only for evaluation.

## Reproduce

The [rerun](https://github.com/eole-nlp/eole/tree/f443e921d5c38249d3646093ce4cfec81e214616)
groups cached rollouts by prompt length and uses the base checkpoint's EOS.
It repeats the original splits and seeds with fresh training. The same
seed can give different samples across hardware or software versions.

From the repository root, follow the [Qwen conversion instructions](../scheduling/README.md)
through `eole convert HF` with Qwen/Qwen3.5-0.8B-Base revision
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. Use a fresh directory, a BF16
GPU and at least 50 GB free beyond the converted weights. Install PyArrow
and huggingface_hub alongside Eole's training dependencies.

```bash
CUDA_VISIBLE_DEVICES=0 python recipes/rl/gsm/compare.py /tmp/qwen-base /tmp/gsm-compare
```

The script runs the warm start and 21 continuations sequentially.
It keeps raw predictions, YAML files, logs, model weights and `results.json`.
Continuation optimizer states are discarded. Repeating the command skips
completed runs. Use a new directory when changing the protocol. Hardware
and software can change sampled answers.

For a short pipeline check, `bash recipes/rl/gsm/experiment.sh /tmp/qwen-base /tmp/gsm-smoke`
runs the earlier 16-step pilot with two-shot evaluation, offline filtering
and an optional supervised term. Its scores are not comparable with this protocol.
