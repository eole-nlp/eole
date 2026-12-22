# Supervised fine-tuning of the hybrid decoder

Run these commands from this recipe directory with the training dependencies
and the original tokenizer and vocabulary. Choose a completed checkpoint and
an unused output directory. The checkpoint may be from an intermediate step.
Copy it first if it might be removed by checkpoint rotation.

```bash
export BASE_DIR="$PWD"
export BASE_CHECKPOINT="$BASE_DIR/model_fineweb_350m_49k/step_500"
export SFT_OUTPUT="$PWD/sft-output"
eole train -c sft.yaml
```

This small check resets the optimizer and fine-tunes all parameters for two
updates on [four example conversations](sft.jsonl). To train on your own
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
