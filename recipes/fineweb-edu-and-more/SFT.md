# Supervised fine-tuning of the hybrid decoder

Run these commands from this recipe directory with the training dependencies
from the [pretraining guide](README.md) and the original `tokenizer.json`
and `vocab.txt`. Set `BASE_DIR` to the directory containing those files. Choose a completed checkpoint and
an unused output directory. The checkpoint may be from an intermediate step.
Copy it first if it might be removed by checkpoint rotation.

```bash
export BASE_DIR="$PWD"
export BASE_CHECKPOINT="$BASE_DIR/model_fineweb_350m_49k/step_500"
export SFT_OUTPUT="$PWD/sft-output"
eole train -c sft.yaml
```

This small check resets the optimizer and fine-tunes all parameters for two
updates on [four example conversations](sft.jsonl). Each update accumulates
two single-conversation batches. At step 2, Eole scores [one held-out
conversation](sft-valid.jsonl) and saves `$SFT_OUTPUT/step_2`. This checks
the training and validation paths. A single answer gives a noisy quality estimate.

To train on your own
data, change the input paths, step count and save interval in [sft.yaml](sft.yaml).
Use the same transform for validation. Keep token normalization enabled and
leave the legacy `zero_out_prompt_loss` flag off.

## Input and supervision

Each JSON line contains a `messages` list with an optional system message,
then alternating user and assistant messages ending with an assistant reply.
For single-turn pairs, set `path_src` and `path_tgt` to aligned plain-text
files with one prompt and one reference answer per line.

The `sft_tokenize` transform uses one fixed text template for this decoder.
System and user turns are encoded as `role: content` followed by a newline.
Each user turn is followed by the literal prefix `assistant:`, then the
separately encoded answer and one EOS. To generate, provide a conversation
ending in a user message. The transform emits the same assistant prefix.
When serving this checkpoint, keep `sft_tokenize` active. Chat requests pass
the messages to that transform once, even if the checkpoint also contains a
Jinja template. Use text turns with an optional initial system message and
alternating user and assistant messages. Tool calls are unsupported.
The fixed SFT format ignores `enable_thinking` and `reasoning_effort`.
Use a tokenizer with separate padding and EOS IDs and an empty decoder start
token. Other model families may require their own chat templates.

| `loss_on` | Supervised next tokens |
| --- | --- |
| `assistant` | Every assistant answer and its EOS |
| `completion` | Only the final answer and its EOS |
| `full` | All next tokens, including prompts and role headers |

Only selected targets contribute to the cross-entropy and token divisor.
The model sees the complete retained input, including masked prompt tokens.
The completion limit includes EOS. If the last answer is too long, the
transform keeps its beginning without adding an artificial EOS. It drops
oldest context tokens first to fit the window and retains at least one
context token before the first retained token of the final answer.

## Generate a reply

Run this before resuming so checkpoint rotation keeps the example available.
Use one JSON object per line, without a reference answer or an empty
assistant turn. The checkpoint saves the transform configuration and tokenizer.

```bash
echo '{"messages":[{"role":"user","content":"Name two colors."}]}' > "$SFT_OUTPUT/prompt.jsonl"
eole predict --model_path "$SFT_OUTPUT/step_2" \
  --src "$SFT_OUTPUT/prompt.jsonl" --output "$SFT_OUTPUT/reply.txt" \
  --beam_size 1 --max_length 8 --gpu_ranks 0
cat "$SFT_OUTPUT/reply.txt"
```

## Continue fine-tuning

For a fresh SFT run, `reset_optim: all` starts a new optimizer and schedule
from the chosen base weights. To continue an existing SFT run, copy
`sft.yaml` to `sft-resume.yaml`, set `training.reset_optim` to `none` and
increase `training.train_steps` to `4`. Keep the same data and output path.

```bash
export BASE_CHECKPOINT="$SFT_OUTPUT/step_2"
eole train -c sft-resume.yaml
```

The example restores the optimizer and runs steps 3 and 4. With
`keep_checkpoint: 1`, copy any checkpoint you want to keep before continuing.
The pretraining stream sidecar has no role in this stage.

For a longer run, split conversations before training so related turns
stay together. Point `data.train.path_src` and `data.valid.path_src` to
separate files. Set the validation and save intervals to coincide if you
want to compare saved models. Compare validation perplexity across checkpoints
with the same masking and truncation settings. Also generate replies to a
fixed set of held-out prompts to check instruction following and formatting.
