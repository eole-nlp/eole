# Inference comparison results

Original measurements on one RTX 5090 used Eole engine commit `647ecf5`, PyTorch
2.15.0+cu132, FlashAttention 2.8.3, FLA 0.6.0 and Transformers 4.57.6.
The local CUDA extension came from a checkout with the same `csrc` tree.
The [registry](models.json) identifies the converted weights. These are small
regression workloads. They do not measure performance across model families
or establish production quality.

## Qwen3.8 MTP

### After matching Gated DeltaNet verification to decode

With the verifier changes on top of `7b1b221`, greedy and three-token MTP
produced **identical token IDs and text on all eight prompts** on the RTX
5090. Both runs used eager execution, batch size one, the same Qwen3.8-27B
RedHat INT4 checkpoint and a 512-token cap. Five prompts reached the cap.
The 3,225 comparisons include 37 positions tied on at least one path.
MTP accepted 2,117 of 3,304 proposals (64.1%). The earlier runs followed
different continuations, so their acceptance rates cover different workloads.

Three rounding decisions matter in the hybrid layers.

- Run the same convolution update as decode on a private history for each
  verifier position. FLA applies SiLU before the BF16 store.
- Round the updated recurrent state to the cache dtype after computing each
  output, including during replay of a partially accepted draft. The fused
  kernel keeps the rounded state on chip for 128-wide BF16 heads.
- Use the single-token reduction order for every paired A/B projection row.

The four-prompt, 96-token check with draft length one also matched all
367 decisions. See [the reproduction commands](README.md#reproduce-a-run).

**Precision limit.** The three-token run still had 13 different selected
log probabilities (mean absolute delta 0.000046 over all decisions, maximum
0.0703125). At token 119 of the sorted-lists prompt the final hidden vectors
were bit-identical. An FP32 dot product for token 23024 gave 25.187538 on
both paths. The original batched and single-row BF16 vocabulary projections
returned 25.125 and 25.25 respectively, on opposite sides of the rounding
boundary. Both chose the same token. Dense BF16 projections inside other
models can also vary with row count. Exact matches on this fixture do not
guarantee identical scores or continuations on arbitrary inputs.

**Timing check.** On an RTX 4090, prompts 1, 3, 7 and 8 each ran for 64
tokens. Median throughput over three uninstrumented eager passes was
42.3 tokens/s for the original MTP, 42.0 for the revised MTP and 23.3
for greedy. This short run measures the tradeoff on one system. The original
MTP matched three greedy completions and the revised MTP matched all four.

### Original baseline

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

For the original leap-year disagreement at token 23, 4,262 of the 5,120
final hidden coordinates differed at the same prefix. Reprojecting onto
the two competing vocabulary rows in FP32 favored token 5129 in both cases.
Greedy BF16 rounded both logits to 24.125, selecting the first tied ID
(220). The verifier's BF16 logits favored 5129. The first hidden difference
was already present at token 2, before the generated sequences diverged.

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

## Three-way Qwen3.8 decoding smoke test

RTX 5090, Eole engine `5a16f618`, PyTorch 2.16.0+cu132, FlashAttention 2.8.3,
FLA 0.6.2, eager BF16 compute with the registered Qwen3.8-27B INT4 weights.
The CUDA extension was built from 0.7.5 with identical native sources.
The DFlash2 BF16 drafter used block size 8, weights SHA-256
`67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c`
and configuration SHA-256
`873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980`.

All three modes matched on 334 coding tokens and 16 translation tokens.
Both sandboxed coding tasks passed in every mode after restoring Eole newline
markers in the saved generations. Both WMT17 smoke translations matched the
references (chrF 100). No output reached its token limit.

| Coding mode | End-to-end tok/s | Stream decode tok/s | First content ms | Peak GiB | Accepted |
|---|---:|---:|---:|---:|---:|
| Greedy | 23.96 | 24.33 | 148 | 18.51 | — |
| MTP (3) | 54.82 | 59.90 | 148 | 18.83 | 79.9% |
| DFlash2 (7) | 82.82 | 94.41 | 152 | 22.44 | 63.9% |

The two short translations ran at 18.23, 28.54 and 27.31 end-to-end tok/s
respectively. The ordering changed with the workload. These are medians over
two timed passes and one separate streaming pass over the two coding prompts.
Use [the reproduction commands](README.md#three-way-decoding-check) for a
smoke test. Broader evaluation is needed before changing defaults.
