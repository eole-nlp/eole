# Muon and AdamW on WMT17 English–German

Muon reached 26.24 validation BLEU at 10K updates. AdamW reached the same
rounded score at 15K. Muon led at all six validation checkpoints, with the
largest gap at 10K (+1.33 BLEU). The gap narrowed to +0.61 at 30K.

## Training

For this historical comparison use the preparation script and settings at
`0fcbb16d`, before global shuffling and the switch to Newstest2014-only
validation. See the [current 50K comparison](README.md#adamw-and-muon-at-50k-steps)
for the updated recipe.
The training set has 5,852,458 sentence pairs. Start two fresh runs of
[wmt17_ende_bpe.yaml](wmt17_ende_bpe.yaml), setting `training.train_steps`
to 30000 and `training.optim` to `adamw` or `muon`. The original Muon baseline
in the validation and test tables used native PyTorch Muon before Eole added
automatic compensation. To reproduce it, use the implementation at
`0fcbb16d`. The current BF16 recipe uses the compensated update described
below. Give each run separate
`save_data` and `training.model_path` paths. Keep the same data and vocabulary.

Both runs used seed 1234, six layers per stack, width 1024, 16 heads, FFN
width 4096, 32K BPE merges and a shared 36K vocabulary cap. Each update
accumulated ten 5000-token batches. Both used BF16 with AMP disabled, Noam
with multiplier 2 and 4000 warmup updates, and no gradient clipping.

The experiment used Eole at `cf126b08` with the Muon changes, PyTorch
2.16.0 and Optimi 0.3.3. Eole selected Optimi AdamW for the baseline.
The Muon run used PyTorch Muon with `match_rms_adamw` for hidden matrices
and PyTorch AdamW for the remaining parameters, including tied embeddings.
AdamW ran on an RTX 4090 (5h 22m) and Muon on an RTX 5090 (4h 38m).
These times include validation. Different GPUs prevent isolating optimizer
throughput from hardware speed.

## Validation on Newstest2014 and Newstest2015

Eole evaluated the combined 5,172 sentences every 5000 updates.

| Updates | AdamW BLEU | Muon BLEU | AdamW perplexity | Muon perplexity |
| ---: | ---: | ---: | ---: | ---: |
| 5K | 21.43 | 22.53 | 24.67 | 22.32 |
| 10K | 24.91 | 26.24 | 17.53 | 16.56 |
| 15K | 26.24 | 27.19 | 15.76 | 15.15 |
| 20K | 27.03 | 27.56 | 14.68 | 14.49 |
| 25K | 27.41 | 28.13 | 14.21 | 14.14 |
| 30K | 27.45 | 28.05 | 14.32 | 14.35 |

## Kahan compensation on the same validation split

A separate 30K run on the RTX 4090 used the same BF16 recipe and seed with
Kahan summation, now automatic for pure BF16 and FP16 training.
Only Muon matrices received compensation. The auxiliary AdamW, Noam schedule
and Newton–Schulz settings were unchanged.

| Updates | Muon BLEU | Muon + Kahan BLEU | Muon perplexity | Muon + Kahan perplexity |
| ---: | ---: | ---: | ---: | ---: |
| 5K | 22.53 | 22.31 | 22.32 | 22.25 |
| 10K | 26.24 | 25.78 | 16.56 | 16.68 |
| 15K | 27.19 | 26.84 | 15.15 | 15.09 |
| 20K | 27.56 | 27.73 | 14.49 | 14.35 |
| 25K | 28.13 | 28.09 | 14.14 | 13.87 |
| 30K | 28.05 | 28.31 | 14.35 | 13.93 |

Compensation trailed on early BLEU and finished 0.26 BLEU ahead at 30K.
Final token accuracy was 70.71% versus 70.17%. This single-seed comparison
used different GPUs.

## Test on Newstest2016

We decoded all 2,999 sentences with beam size 5 and 4096-token batches at
25K and 30K. We evaluated the frozen Kahan checkpoints after the original
AdamW and Muon comparison, using the same test split and scoring setup.
SacreBLEU used the recipe's truecased, tokenized text with
`--tokenize none`. For [native Eole scoring](../scoring/comet_native/README.md),
we ran Moses detokenization on sources, translations and references.
We used FP16 checkpoints and averaged the sentence scores.
[COMETKiwi-23 XL](https://huggingface.co/eole-nlp/wmt23-cometkiwi-da-xl-eole-fp16)
used source and translation. [XCOMET-XXL](https://huggingface.co/eole-nlp/xcomet-xxl-eole-fp16)
also used the German reference.

| Updates | Optimizer | BLEU | COMETKiwi-23 XL | XCOMET-XXL |
| ---: | :--- | ---: | ---: | ---: |
| 25K | AdamW | 32.22 | 0.6628 | 0.9062 |
| 25K | Muon | 32.33 | 0.6713 | 0.9130 |
| 25K | Muon + Kahan | 32.16 | 0.6757 | 0.9131 |
| 30K | AdamW | 33.39 | 0.6349 | 0.8964 |
| 30K | Muon | 33.68 | 0.6509 | 0.9004 |
| 30K | Muon + Kahan | 33.76 | 0.6602 | 0.9063 |

All three runs scored higher on both neural metrics at 25K and higher on
BLEU at 30K. At 30K, Kahan led native Muon on all three metrics. At 25K,
Kahan had lower BLEU, higher COMETKiwi and nearly identical XCOMET.
The intervals below use unrounded sentence scores.

| Updates | Metric | Muon minus AdamW | 95% paired bootstrap interval |
| ---: | :--- | ---: | :--- |
| 25K | COMETKiwi-23 XL | +0.0084 | [0.0040, 0.0129] |
| 25K | XCOMET-XXL | +0.0068 | [0.0038, 0.0098] |
| 30K | COMETKiwi-23 XL | +0.0160 | [0.0100, 0.0221] |
| 30K | XCOMET-XXL | +0.0039 | [−0.0002, 0.0081] |

| Updates | Metric | Muon + Kahan minus native Muon | 95% paired bootstrap interval |
| ---: | :--- | ---: | :--- |
| 25K | COMETKiwi-23 XL | +0.0044 | [0.0002, 0.0085] |
| 25K | XCOMET-XXL | +0.0001 | [−0.0026, 0.0028] |
| 30K | COMETKiwi-23 XL | +0.0094 | [0.0040, 0.0148] |
| 30K | XCOMET-XXL | +0.0059 | [0.0023, 0.0095] |

We resampled the paired sentence differences with replacement 10,000 times
(seed 42) and took the 2.5th and 97.5th percentiles of the means. These
intervals measure variation across sentences. With one training seed,
we cannot estimate variation across runs.
