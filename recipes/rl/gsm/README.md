# Comparing GRPO with supervised training on GSM8K

See also [Countdown](../countdown/README.md) for the follow-up with only verifier feedback.

Does learning from both correct and incorrect answers help more than
imitating a correct sample? We compare **GRPO** with **online filtered SFT**
using the same number of sampled answers, then compare both with **gold SFT**
using human solution annotations. All three start from the same
Qwen3.5-0.8B-Base checkpoint after supervised warm-up.

## Results

**GRPO improved over the warm checkpoint. It did not establish an advantage
over online filtered SFT. Gold SFT won on greedy GSM8K accuracy in all three
seeds.** This result applies to this model, warm start and training budget.

| Method | GSM8K greedy | SVAMP greedy | GSM8K pass@1 | GSM8K pass@8 |
| --- | ---: | ---: | ---: | ---: |
| Warm checkpoint | 27.37% | 38.00% | 15.33% | 43.75% |
| GRPO | 34.72% | 38.87% | 36.95% | 55.99% |
| Online filtered SFT | 35.68% | 42.53% | 38.51% | 56.77% |
| Gold SFT | 40.89% | 43.90% | 27.15% | 62.76% |

Greedy accuracy uses all 1,319 GSM8K and 1,000 SVAMP questions. The
sampling columns use eight draws per question on a fixed 128-question
GSM8K subset. The warm checkpoint was evaluated once. Continuations
show the mean across seeds 11, 22 and 33.

| GSM8K greedy | Seed 11 | Seed 22 | Seed 33 |
| --- | ---: | ---: | ---: |
| GRPO | 35.25% | 33.59% | 35.33% |
| Online filtered SFT | 34.04% | 36.62% | 36.39% |
| Gold SFT | 40.41% | 41.70% | 40.56% |

| GRPO minus comparator on greedy GSM8K | Percentage points | 95% interval over questions | 95% interval over seeds and questions |
| --- | ---: | ---: | ---: |
| Warm checkpoint | +7.35 | +5.48 to +9.25 | +5.16 to +9.55 |
| Online filtered SFT | −0.96 | −2.25 to +0.35 | −3.54 to +1.62 |
| Gold SFT | −6.17 | −7.81 to −4.55 | −8.62 to −3.82 |

**Why the sampling columns differ.** Across the 384 question and seed
pairs, GRPO answered correctly on all eight draws for 95 pairs, compared
with 17 for gold SFT and 99 for filtered SFT. But gold SFT produced at
least one correct answer for 241 pairs, compared with 215 for GRPO and
218 for filtered SFT. GRPO beat gold SFT by 9.80 points on sampled
pass@1 (crossed interval +4.79 to +15.40). Filtered SFT had the highest
mean pass@1. There is no clear advantage specific to GRPO here.

**Transfer varied substantially.** GRPO scored 48.6%, 30.0% and 38.0% on
SVAMP. Filtered SFT ranged from 41.2% to 43.6% and gold SFT from 42.1%
to 45.3%. These three runs give limited information about seed variation.

### Learning-rate selection

| Correct on 256 development questions | 1e-6 | 2e-6 | 5e-6 | 1e-5 |
| --- | ---: | ---: | ---: | ---: |
| GRPO | 92 | 86 | 28 | 0 |
| Online filtered SFT | 100 | 90 | 8 | 0 |
| Gold SFT | 114 | 114 | 105 | 77 |

All methods selected the smallest rate tested, 1e-6. At 5e-6 filtered
SFT returned 1 or 2 on 96 questions. This sweep leaves open whether
smaller rates improve stability.

### Execution

The run reused the pilot warm checkpoint after comparing the training
and validation files byte for byte. It used Python 3.12, PyTorch
2.16.0+cu132 and fla-core 0.6.2. The RTX 5090 ran GRPO tuning and final
seeds 11 and 33. The RTX 4090 ran both SFT sweeps, seed 22 and the warm
evaluation. Both cards ran independently. All methods used identical
training files within each seed. The logs confirm 1,600 gold examples
or 12,800 sampled responses per continuation.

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

The [recorded run](https://github.com/eole-nlp/eole/tree/49b64e5682d32e822928dd895826efdaf807ea9a) used left-padded rollout
batches. Current training groups equal-length prompts together to keep
token positions independent of neighboring prompts. This changes sampling
order, so the same seed can produce different results.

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
