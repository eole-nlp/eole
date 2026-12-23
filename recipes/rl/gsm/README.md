# Does GRPO improve Qwen3.5-0.8B-Base on word problems?

This pilot compares four continuations from a shared checkpoint on
[GSM8K](https://huggingface.co/datasets/openai/gsm8k) and tests transfer to
[SVAMP](https://github.com/arkilpatel/SVAMP). The verifier checks the final
number. A correct answer can have an invalid derivation.

## Results

Pure GRPO did not beat continued SFT on greedy accuracy. GRPO with a
supervised term scored highest on GSM8K by two questions, with seven
wins and five losses against continued SFT. It trailed by five on SVAMP.

| Model | GSM8K /128 | SVAMP /128 | GSM8K pass@1 /256 | GSM8K pass@8 /32 | Mean characters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 32 | 65 | 12 | 10 | 32.1 |
| Warm SFT | 41 | 39 | 31 | 14 | 33.8 |
| Continued SFT | 43 | 45 | 32 | 17 | 34.0 |
| Filtered SFT | 40 | 46 | 54 | 18 | 33.8 |
| GRPO | 41 | 36 | 38 | 15 | 33.7 |
| GRPO + SFT | 45 | 40 | 39 | 16 | 33.8 |

Greedy columns count correct answers on two fixed panels. Sampled pass@1
is the fraction correct across eight independent draws for each of the
first 32 GSM8K panel questions. Pass@8 counts questions with at least one
correct draw. This is oracle coverage. Picking the right sample would
require another mechanism.

On GSM8K, pure GRPO solved eight questions that continued SFT missed and
lost ten that SFT solved. On SVAMP the same comparison was two wins and
eleven losses. One short run with one seed cannot establish a general ranking.

**Transfer deserves attention.** On a question about distributing 28
marbles two at a time, the base answered 14. After the warm start the model
wrote `28/2=14; 14/2=7` and answered 7. Across the 128 SVAMP questions,
the gold value appeared as an equation result before a wrong final answer
18 times for base, 28 for warm, 21 for continued SFT and 29 for GRPO.
This exploratory count includes coincidental matches. It suggests testing
a mix of one-step and multi-step solutions before scaling up.

## Protocol

* Use the converted text decoder, BF16 and completion-only labels. Shuffle
  GSM8K training examples with calculator annotations using seed 740.
  Keep their annotated equations and final numbers. Warm up on 3,000
  examples for 375 updates at 1e-5 with batch size eight and seed 42.
  Reserve the next 32 for validation and use the following 64 for continuations.
* Reset AdamW for each continuation. Use seed 11, 16 updates, batch size
  four and learning rate 2e-6. Continued SFT uses the annotated solutions.
  Filtered SFT keeps the first correct solution among four samples from
  the frozen warm model per question and cycles through the 25 accepted
  solutions. These runs match optimizer steps. Compute and label access differ.
* GRPO samples four completions per prompt online with one update per
  batch, exact MATH reward and zero KL. Only 22/64 groups had varied
  rewards. Adding `rl_sft_coef: 0.1` also trains on gold solutions by
  adding 0.1 times the mean negative log likelihood per gold token.
  That arm had 24/64 groups with varied rewards. The default weight is zero.
* Sample 128 questions from each of GSM8K test and SVAMP with seed 741.
  All evaluation prompts include the same two examples from the warm split.
  Training and filtering use standalone prompts. Decode up to 96 tokens,
  stop scoring at the next user turn, and compare exact numeric answers.
  Sampling uses temperature one and the full distribution. The evaluation
  panel has no exact question overlap with either training split.
* Training loop wall times were 38 s for SFT, 6 s for filtered SFT
  (plus candidate mining), 62 s for GRPO and 213 s for the mixed arm.
  These include compilation and concurrent workloads. The mixed arm ran
  on a 4090, the other training runs on a 5090. These timings are unsuitable
  for benchmarking throughput.

## Reproduce

From the repository root, follow the [Qwen conversion instructions](../scheduling/README.md)
through `eole convert HF` with Qwen/Qwen3.5-0.8B-Base revision
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. Use a new output directory
and allow about 35 GB beyond the converted model. This run used Python
3.12, PyTorch 2.16.0+cu132 and fla-core 0.6.2. The script runs sequentially
on one GPU. Hardware and library versions can change sampled results.

```bash
python -m pip install pyarrow huggingface_hub
CUDA_VISIBLE_DEVICES=0 bash recipes/rl/gsm/experiment.sh /tmp/qwen-base /tmp/gsm-pilot
```

The output includes per-arm YAML files, logs, checkpoints, raw predictions
and `results.json`. To rescore, run `python recipes/rl/gsm/score.py /tmp/gsm-pilot`.
