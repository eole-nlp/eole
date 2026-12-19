# Inference comparison results

Measured on one RTX 5090 using Eole engine commit `647ecf5`, PyTorch
2.15.0+cu132, FlashAttention 2.8.3, FLA 0.6.0 and Transformers 4.57.6.
The local CUDA extension came from a checkout with the same `csrc` tree.
The [registry](models.json) identifies the converted weights. These are small
regression workloads. They do not measure performance across model families
or establish production quality.

## Qwen3.8 MTP

On the eight [prompts](prompts.txt) with a 512-token cap, **7 of 8 completions
diverged** between eager greedy decoding and three-token MTP on the same
RedHat INT4 checkpoint. Five responses in each run reached the cap. MTP
accepted 2,162 of 3,247 drafts (66.6%).

At all seven first disagreements the same two target tokens traded places,
with an exact tie on one side at the returned score precision. Across 1,456
matching prefix decisions only 11 had a tie on either side. The mean absolute
difference in selected log probability on those matching prefixes was 0.00466,
with a maximum of 0.10156. Comparisons stop when the prefix changes.

| Prompt | First changed token, 1-based | Greedy margin | MTP margin |
|---|---:|---:|---:|
| Merge sorted lists | No change | — | — |
| Leap years | 23 | 0 | 0.125 |
| Cardboard box | 151 | 0 | 0.125 |
| Lighthouse | 7 | 0.12109 | 0 |
| CSV parser | 48 | 0.125 | 0 |
| Apple density | 78 | 0 | 0.125 |
| SQL ranking | 453 | 0.25 | 0 |
| Bicycle | 191 | 0 | 0.125 |

For the four prompts that diverged before token 96, a second experiment
used the same 96-token cap on all paths. Draft length three reproduced
all four first divergences. With length one, leap years still changed at
23, lighthouse moved to 31, CSV moved to 53 and the apple answer matched
through 96. This selected subset tests sensitivity to chunk length.

**Next experiment:** at the first differing step, replay the identical
prefix and compare the final hidden state and the two competing logits
before BF16 rounding. These traces cannot distinguish a recurrent-state
difference from rounding in the output projection or softmax. Shortening
the draft alone did not restore agreement.

## Translation and scoring

The 16 English–German pairs come from the bundled WMT17 smoke training
fixture. The translator received English text. COMETKiwi scored the fixed
English and German pairs independently of the generated translations.

- Qwen3.5-0.8B with 150 dense INT8 projections matched BF16 on 16/16
  translations and all 112 token decisions. Both scored 81.82 chrF. Mean
  absolute selected log probability difference was 0.00878. The first run
  measured 32.13 vs 34.44 tokens/s (BF16 vs INT8). The repeat measured
  34.95 vs 34.49. There is no consistent speed advantage here.
- WMT22 COMETKiwi scored 0.821032 on average with FP32 compute and
  0.821075 with FP16. Mean absolute segment difference was 0.000223 and
  maximum difference was 0.000802. Both used the same FP16 checkpoint.
  The original upstream revision was unavailable. The registry pins the
  converted file by SHA-256.

## Whisper tiny

Eight frozen FLEURS English clips (70.04 seconds) ran in BF16 with greedy
decoding, two warmup batches and three measured passes. The data digest was
`908dcf12ab68d8a4aeb4ca8dd49ada8b10f3701f829f161a41089a56c46ffd1d`.

| Path | Median audio seconds per wall second | English normalized WER |
|---|---:|---:|
| Transformers, batch 1 | 123.12 | 9.62% |
| Eole, batch 1 | 121.08 | 9.62% |
| Eole, batch 4 | 310.54 | 10.26% |

Eole batch one matched seven Transformers transcripts exactly. Increasing
Eole's batch size to four changed one transcript and raised WER by 0.64
percentage points. The larger batch processed 2.56 times as much audio per
second. The same quality results held in both runs. Evaluate longer and
multilingual samples before choosing a default batch size.

See [reproduction commands](README.md) for all four workloads.
