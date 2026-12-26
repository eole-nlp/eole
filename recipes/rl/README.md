# RL fine-tuning recipes

See the [350M arithmetic experiment](MATH_DEMO.md) for a complete SFT and GRPO run.

Fine-tune an existing checkpoint with on-policy REINFORCE and a registered
scorer reward. Run commands from the repository root on a source checkout after
0.6.0. `reinforce.yaml` is a configuration template: provide a compatible base
checkpoint, tokenizer/vocabulary, and aligned prompt/reference files before
launching. It does not download a model or dataset.

### Decoder input limits

SFT, DPO and the evaluation scripts encode the user line and the assistant
prefix separately. Rollouts use the same prompt from the completion mask.
Use a tokenizer matching both sides of the loaded checkpoint and distinct
padding and EOS IDs. The reference checkpoint must agree on those IDs.

For DPO, both answers must fit including EOS. For decoder REINFORCE and
GRPO, leave room for the complete reference and for `rl_gen_max_length`
generated tokens. The prompt length plus the longer of those two lengths
minus one must fit both `sft_tokenize.max_length` (when set) and the decoder
context. The final token is predicted from the preceding tokens. Oversized
reward inputs fail with a corpus or file and one-based line number as the
stream is read. Ordinary SFT still supports truncation.

## Decoder-only smoke test

From [the hybrid recipe](../fineweb-edu-and-more/SFT.md), set the same
`BASE_DIR` and `BASE_CHECKPOINT` as for SFT and choose a fresh output.

```bash
export SFT_OUTPUT="$PWD/reinforce-output"
eole train -c ../rl/decoder.yaml
```

Use one device and `sft_tokenize` with `loss_on: completion`. The final
assistant answer supplies the reward reference. Only the preceding prompt
goes to generation. The example uses sentence chrF for a wiring check.
Use a higher-is-better scorer appropriate to your task for real training.
Reserve context space for the rollout. Decoder sampling uses full prefixes,
temperature one and no top-k or nucleus filtering. Padding is excluded.

The loss averages trajectories across all accumulated batches once. The
batch baseline uses the same population. The sampled sum of policy minus
reference log probabilities is a detached reward cost. Monitor rewards
and validation scores. Training policy loss has no perplexity interpretation.

## Status

| Algorithm | Status |
|-----------|--------|
| REINFORCE | Decoder-only and encoder-decoder |
| DPO       | Decoder-only offline pairs (`dpo.yaml`) |
| GRPO      | Decoder-only grouped rollouts |
| PPO       | Planned (clipped surrogate objective + value model) |

Setting `training.rl_algorithm` to `ppo` currently raises a
`NotImplementedError` — these names are reserved so existing configs keep
working once those algorithms land.

## REINFORCE

### How it works

`reinforce.yaml` fine-tunes an existing checkpoint (`train_from`) with
on-policy REINFORCE:

1. For each prompt in the batch, the **current policy** (the model being trained)
   samples a completion using the configured generation parameters.
2. The completion is scored by the configured `rl_reward_metric` scorer.
3. `reward - batch_mean(reward)` is used as the REINFORCE advantage, which
   reduces variance without needing a learned value function.
4. Optionally, a **KL penalty** against a frozen reference model is added to
   prevent the policy from drifting too far (controlled by `rl_kl_coef`).

### Running training

Adapt `reinforce.yaml` to your paths and then launch with:

```bash
eole train --config recipes/rl/reinforce.yaml
```

Edit the nested `training:` fields in a copy of the YAML to change model paths,
reward metric, or KL coefficient. Point `train_from` and `rl_reference_model` at
the same starting checkpoint when enabling the KL penalty. If GPU memory is
limited, begin with short rollouts and small batches; the frozen reference and
neural reward models consume additional memory.

### Reward metric (`rl_reward_metric`)

`rl_reward_metric` must be the name of any scorer registered in `eole.scorers`.
Available built-in scorers:

| Scorer name      | Reference-free? | Notes |
|------------------|-----------------|-------|
| `BLEU`           | No (needs `path_tgt`) | Fast lexical metric |
| `CHRF`           | No (needs `path_tgt`) | Character n-gram F-score |
| `TER`            | No (needs `path_tgt`) | Translation edit rate |
| `COMET`          | No (needs `path_tgt`) | Neural MT metric (requires `unbabel-comet`) |
| `COMET-KIWI`     | Yes | Quality-estimation COMET (no references needed) |
| `EOLE-COMET`     | No | COMET model converted with `eole convert COMET` |
| `EOLE-COMET-KIWI`| Yes | QE COMET model converted with `eole convert COMET` |
| `EOLE-XCOMET`    | Optional reference | xCOMET scalar scoring supports source + hypothesis without a reference |
| `EOLE-METRICX`   | No | MetricX model converted with `eole convert MetricX` |
| `EOLE-METRICX-QE`| Yes | MetricX QE model (reference-free) |
| `WER`            | No (needs `path_tgt`) | Word error rate |

Reference-free scorers (marked *Yes*) do not require `path_tgt`, but the field
is still needed for batch normalization — point it at a dummy file with one
placeholder token per line if you have no references.

For translation reward experiments without references, choose a quality-estimation
scorer such as `COMET-KIWI` or `EOLE-COMET-KIWI`. These translation metrics are
not general-purpose coding or chat preference reward models. See the
[scoring recipes](../scoring/README.md) for scorer configuration and checkpoints.

### Reference model (`rl_reference_model`) and KL penalty

The **reference model** (`rl_reference_model`) is a *separate frozen checkpoint*
used only to compute a KL-divergence penalty that keeps the policy from
diverging too far from its starting point. It is **not** the reward/scorer model.

Key design questions:

| Question | Answer |
|----------|--------|
| Can the reference model be the same checkpoint as `train_from`? | **Yes — this is the recommended setup.** Point `rl_reference_model` at the same checkpoint you start from. It stays frozen while the policy is updated. |
| Can the reference model be an averaged checkpoint (e.g. SWA)? | **Yes.** Any valid EOLE checkpoint works. Using an averaged checkpoint as the reference can provide a more stable anchor. |
| Can the reference model be the *currently training* model? | **No.** The reference must be a fixed, frozen checkpoint. Using a moving model would defeat the purpose of the KL penalty (it would always be zero). |
| What does `rl_kl_coef: 0` mean? | The KL penalty is disabled entirely; `rl_reference_model` is ignored and no reference model is loaded. Use this when you want pure REINFORCE without any KL regularization. |

```yaml
training:
    rl_kl_coef: 0.05                      # non-zero: reference model is loaded and frozen
    rl_reference_model: base_model/checkpoint  # same as train_from is fine
```

### Key `training:` fields

| Field | Default | Description |
|-------|---------|-------------|
| `rl_algorithm` | — | `reinforce` (use `grpo` for grouped sampling) |
| `rl_reward_metric` | — | Scorer name (required) |
| `rl_baseline` | `batch_mean` | `batch_mean` (subtract batch-mean reward) or `none` |
| `rl_kl_coef` | `0.0` | KL-penalty weight; `0` disables the penalty and the reference model |
| `rl_reference_model` | `null` | Frozen reference checkpoint; required when `rl_kl_coef != 0` |
| `rl_gen_max_length` | `256` | Maximum tokens to generate per rollout |
| `rl_gen_temperature` | `1.0` | Sampling temperature for rollouts |
| `rl_gen_top_k` | `0` | Top-k sampling (`0` = disabled) |
| `rl_gen_top_p` | `0.0` | Nucleus (top-p) sampling (`0` = disabled) |

## Compare hybrid checkpoints

From the hybrid recipe directory, set the three paths to completed checkpoint
directories. The first is also the fixed reference for every comparison.

```bash
python ../rl/evaluate.py "$BASE_CHECKPOINT" "$SFT_CHECKPOINT" "$RL_CHECKPOINT" --output results.json
```

The [four prompts](eval.jsonl) check the evaluation path. For a meaningful
comparison pass `--data heldout.jsonl` with independent prompt and answer
strings. Use the same tokenizer, checkpoint snapshots, software, device,
prompt order, seed and generation limit. Each model gets identical per-row
seeds. The JSON includes predictions, data and tokenizer hashes, exact match
after trimming and case folding, chrF reward, mean completion length and
token-weighted entropy in nats. Length includes sampled EOS. The sampled
mean log ratio to the base estimates forward KL and can be negative on
small samples. The greedy log ratio is descriptive only. Defaults are
`--seed 42 --limit 16`. Reserve room in the context for generated tokens.

## Direct preference optimization

Start in the hybrid recipe directory with the original vocabulary, tokenizer
and `BASE_CHECKPOINT` as in the SFT example. Use a fresh output directory.

```bash
export BASE_DIR="$PWD"
export SFT_OUTPUT="$PWD/dpo-output"
eole train -c ../rl/dpo.yaml
python ../rl/evaluate.py "$BASE_CHECKPOINT" "$SFT_OUTPUT/step_2" --output dpo-results.json
```

Replace [training pairs](pairs.jsonl) and [validation pairs](pairs-valid.jsonl)
with separate local JSONL files. Each line contains three nonempty strings.

```json
{"prompt":"What is two plus three?","chosen":"Five.","rejected":"Seven."}
```

Use one text decoder on one device, sentence batches, and the same
single-turn user and assistant format as SFT. The reader streams in file
order and repeats training data. Shuffle before training. It rejects
overlong pairs to preserve identical prompt context. Each answer includes EOS.

Keep `rl_reference_model` fixed at the original checkpoint even when
resuming the policy. DPO uses summed conditional answer log probabilities.
The reward margin is `dpo_beta` (default 0.1) times the chosen minus rejected
log likelihood ratios against the frozen reference. The objective averages
negative log sigmoid of this margin over accumulated pairs. Validation
reports mean loss, mean margin and the fraction of strictly positive margins.
Identical starting weights give loss near 0.693 with dropout disabled.
To stop after three consecutive validations without improvement, set
`early_stopping: 3` and provide a nonempty `valid` preference file.
DPO minimizes `dpo_loss` by default. To maximize a different metric set
`early_stopping_criteria` to `preference_accuracy` or `reward_margin`.
A tie consumes one validation of patience. Set `valid_steps` within the run.

Each improvement saves a checkpoint even between periodic saves. With a
positive `keep_checkpoint`, the best step survives outside the rolling window
until replaced. With `keep_checkpoint: 0`, no files are saved. Python exposes
`best_step` and `best_checkpoint` on the training result. The ordinary
`checkpoint` still refers to the final step. Selection restarts with the default iterator restart.

For exact DPO continuation use `pipeline.resume(step_path, mode="exact")`
or set `training.train_from` to a completed step, `reset_optim: none` and
`resume_mode: exact`. Keep the prior best step directory available.
The saved byte offset, line and repeat count advance only after an update.
The worker checks content hashes for both JSONL files, tokenizer and frozen
reference metadata and weights, read once at startup. Keep those files
immutable while training. Validation always starts from its first pair.
Leave `early_stopping: 0` to disable selection.
The four training pairs and one validation pair only exercise the workflow.

## Verifiable arithmetic rewards

Run `eole train -c ../rl/math.yaml` with the decoder example environment and
a fresh output. Replace the tiny local conversations with GSM8K-style tasks.
The MATH scorer compares exact signed integers, grouped thousands, decimals,
integer fractions and percentages. Give a bare number or finish reasoning
with one line starting with `####` followed by the number. Units, expressions,
multiple markers and zero denominators fail. Invalid gold answers stop training.
Decoder REINFORCE and GRPO reject references that would be truncated.
Set both `max_completion_length` and `max_length` high enough for the full
answer including EOS. Ordinary SFT still allows truncated answers.
By default only correctness
counts. With `rl_format_weight: 0.1`, a well-formed marked answer earns 0.1
even if wrong and correctness contributes the remaining 0.9.

## Group relative policy optimization

See the [Qwen scheduling comparison](scheduling/README.md) for a one-step benchmark with supervised controls.
See the [GSM8K comparison](gsm/README.md) for multi-step word problems, sampled answers and transfer to SVAMP.
See [Countdown](countdown/README.md) for a verifier-only comparison with multiple valid expressions.

Run `eole train -c ../rl/grpo.yaml` in the same environment with a fresh
output. Each accumulated prompt gets four samples. Rewards are standardized
within each prompt using population standard deviation. Constant rewards
produce zero advantage. Monitor `flat_groups` (fraction with no reward spread).
If it stays at one, use a stronger SFT checkpoint or easier prompts. A raw
pretraining checkpoint may never produce a parseable answer.

The example uses two optimizer updates per rollout collection. Old policy
scores and reference scores stay fixed across those updates. The loss clips
token ratios to 1 ± `rl_clip`, adds the nonnegative sampled KL estimator,
then averages tokens within each completion and completions across the update.
`rl_score_batch_size` controls recomputation memory. Steps count optimizer
updates. Resume starts a fresh collection, so save at collection boundaries.
Validation perplexity measures teacher-forced answers. Assess generated
answers separately.

## Rollout placement and benchmark

Use `rl_rollout_batch_size: 4` to sample four independent continuations of
each prompt together. This path uses the hybrid decoder KV and recurrent
caches, saves the sampling log probabilities and frees the caches before
backpropagation. It keeps finished rows in the batch until all rows finish
and drops tokens after the first EOS. Use 1 for the serial full-prefix path.

For two visible GPUs, keep `world_size: 1` and `gpu_ranks: [0]`. Set
`rl_reference_device: 1` to place the frozen reference on CUDA device 1.
Set `rl_rollout_device: 1` to build a sampling replica on that device.
It copies the policy once per collection and stays fixed during reuse.
These stages execute sequentially. The second card can reduce policy-device
memory pressure, but a full replica also consumes memory and transfer time.

From the hybrid recipe directory with `BASE_DIR` and `BASE_CHECKPOINT`
set, run each mode in a fresh process. The benchmark uses temporary output.

```bash
export CUDA_VISIBLE_DEVICES=0,1
for mode in serial local reference generation both; do
  python ../rl/benchmark.py "$mode"
done
```

Each process warms up one update, checks decoder gradient coverage, then
times five complete optimizer updates including generation, chrF scoring,
reference scoring and backward passes. Each update uses both arithmetic
prompts, four samples per prompt, a 32-token cap and scoring batches of two.
The benchmark uses chrF to give the base model a denser reward signal.
The JSON reports the fraction of tied groups per step. Generated token
counts may differ across modes because batching changes random draws.

### Example on the 350M hybrid checkpoint at step 30,000

Each mode generated 1,280 measured tokens. Peak memory is allocated PyTorch
memory in GiB. Updates per second include policy synchronization.

| Mode | Updates/s | Generation tokens/s | Peak 5090 | Peak 4090 | Policy copy ms/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial full prefixes | 0.157 | 43.8 | 4.29 | — | 0 |
| Cached on 5090 | 0.765 | 290.9 | 4.29 | — | 0 |
| Reference on 4090 | 0.785 | 300.0 | 3.60 | 0.72 | 0 |
| Generation on 4090 | 0.736 | 299.3 | 4.29 | 0.72 | 78.8 |
| Both on 4090 | 0.738 | 298.5 | 3.60 | 1.41 | 78.9 |

Start with cached generation on one GPU. Reference offload saved 0.69 GiB
on the policy GPU. Five updates are too few to establish a reliable speed
advantage between the cached placements. Remeasure with your context length
and group size before choosing a placement.

## Reading training reports

Progress metrics cover the current reporting interval. DPO loss and accuracy
are weighted by pair count, reward by sampled response, and flat and accepted
fractions by prompt group. Gold NLL uses supervised tokens. Policy training
reports loss and token throughput. Perplexity applies to teacher-forced
validation. In Python, each progress event exposes `training_metrics` for the
interval so far and `validation_metrics` for that step, empty between validations.

### Exact recovery for decoder conversations

For single-worker SFT, REINFORCE or GRPO, set `training.rl_ordered_stream: true`
from the first run. Use sentence batches and local `train` and optional
`valid` conversation JSONL with only `sft_tokenize`. This reader processes
file order directly, without shuffling, bucketing or loader workers. The
default dynamic reader still supports restarting the iterator.

For all three algorithms, keep the data, tokenizer, reference model (if used),
device and deterministic kernels unchanged. Exact resume does not support
LoRA (`lora_layers` or `lora_embedding`) or weight averaging (`average_decay`).

SFT and REINFORCE can resume from each saved optimizer step with
`pipeline.resume(path, mode="exact")`. The cursor follows the last batch
in the accumulation window, including a partial batch at the end of a file.

For GRPO, choose a save interval divisible by `rl_updates_per_group`. With two updates
per collection, steps 2, 4 and 6 are boundaries. Resume one of those steps
using `pipeline.resume(path, mode="exact")` or the DPO resume settings above.
A separate rollout replica has independent random state and does not support
exact recovery. A mid-collection checkpoint records why exact resume is
unavailable in `recovery.json`. It can still initialize weights or restart
iteration. Keep a boundary checkpoint if the final step falls mid-collection.

GRPO reports cumulative `collected_groups` and `generated_responses` once per
collection, even when responses are reused. Each `schedule_steps` increment
counts as either `applied_updates` or `skipped_updates`. A flat collection
without an auxiliary signal advances the schedule while leaving Adam moments
and weights untouched. KL and supervised terms can still produce updates.
Counters carry across exact resumes and start fresh on iterator restart.

### Offline post-training checks

From the repository root, run `bash tests/run_post_training.sh training`
with the training extra and pytest installed. The fixtures build their own
tiny decoder, tokenizer and data. They exercise SFT, DPO, REINFORCE and GRPO
through checkpoint reload, validation and greedy generation, plus deterministic
recovery. No Hub access is needed after dependency installation.

Use `bash tests/run_post_training.sh gemma3` for both vision layouts with
Transformers 5.25.1 and torchvision 0.29.2. Use `bash tests/run_post_training.sh cuda`
for fixed-response cache parity on a GPU. The workflow pins PyTorch 2.15.0,
records the device and versions in the job summary and fails on skipped cases.
The cached rollout job checks the PyTorch fallback on CUDA. It skips building
`eole._ops` and does not install FlashAttention, so it does not cover native kernels.
The CUDA and distributed jobs follow the repository's `EOLE_GPU_CI` and
`EOLE_DISTRIBUTED_CI` settings.
