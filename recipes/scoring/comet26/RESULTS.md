# COMET-26 results

[Release evaluation](#release-evaluation) · [Extended evaluation](#extended-evaluation) · [WMT22 reproduction](#reproducing-xcomet-table-1) · [Parity and speed](#score-parity-and-throughput) · [Per-direction data](#per-direction-data-and-uncertainty)

## Release evaluation

These experiments adapt the original Unbabel sentence-score heads in Eole using normalized joint supervision. The encoder, learned mix, and XCOMET token classifier stay frozen. The same-source and cross-source ranking terms use rater-normalized cESA labels without clipping. The scalar term uses a bounded transformation. WMT23–24 data provide replay. Checkpoint selection uses WMT25 ranking metrics.

The evaluation uses 6,658 news and 5,537 software system outputs. Software covers the held-out 3-web block. XCOMET reference-mode evaluation covers the 3,236 news and 2,475 software outputs with an independent reference. The same-source agreement and segment Spearman metrics weight language directions equally. Arrows run from original checkpoint to the normalized joint adaptation.

| Model | Holdout | Mode | Same-source agreement ↑ | Segment Spearman ↑ |
|---|---|---|---:|---:|
| [Kiwi](https://huggingface.co/eole-nlp/wmt26-cometkiwi-eole-fp16) | News | Reference-free | 60.53% → 60.97% | 0.288 → 0.297 |
| [Kiwi](https://huggingface.co/eole-nlp/wmt26-cometkiwi-eole-fp16) | Software | Reference-free | 60.28% → 61.22% | 0.280 → 0.304 |
| [Kiwi-XL](https://huggingface.co/eole-nlp/wmt26-cometkiwi-xl-eole-fp16) | News | Reference-free | 59.81% → 60.86% | 0.302 → 0.319 |
| [Kiwi-XL](https://huggingface.co/eole-nlp/wmt26-cometkiwi-xl-eole-fp16) | Software | Reference-free | 60.36% → 61.53% | 0.217 → 0.311 |
| [Kiwi-XXL](https://huggingface.co/eole-nlp/wmt26-cometkiwi-xxl-eole-fp16) | News | Reference-free | 62.41% → 62.35% | 0.318 → 0.320 |
| [Kiwi-XXL](https://huggingface.co/eole-nlp/wmt26-cometkiwi-xxl-eole-fp16) | Software | Reference-free | 64.66% → 64.72% | 0.339 → 0.345 |
| [XCOMET-XL](https://huggingface.co/eole-nlp/xcomet26-xl-eole-fp16) | News | Reference-free | 59.02% → 58.90% | 0.305 → 0.311 |
| [XCOMET-XL](https://huggingface.co/eole-nlp/xcomet26-xl-eole-fp16) | News | With reference | 62.40% → 62.68% | 0.316 → 0.342 |
| [XCOMET-XL](https://huggingface.co/eole-nlp/xcomet26-xl-eole-fp16) | Software | Reference-free | 58.57% → 59.28% | 0.347 → 0.333 |
| [XCOMET-XL](https://huggingface.co/eole-nlp/xcomet26-xl-eole-fp16) | Software | With reference | 63.18% → 65.75% | 0.440 → 0.445 |
| [XCOMET-XXL](https://huggingface.co/eole-nlp/xcomet26-xxl-eole-fp16) | News | Reference-free | 61.61% → 62.69% | 0.359 → 0.373 |
| [XCOMET-XXL](https://huggingface.co/eole-nlp/xcomet26-xxl-eole-fp16) | News | With reference | 63.63% → 66.05% | 0.334 → 0.376 |
| [XCOMET-XXL](https://huggingface.co/eole-nlp/xcomet26-xxl-eole-fp16) | Software | Reference-free | 59.88% → 61.99% | 0.285 → 0.343 |
| [XCOMET-XXL](https://huggingface.co/eole-nlp/xcomet26-xxl-eole-fp16) | Software | With reference | 63.25% → 68.75% | 0.369 → 0.399 |

## Absolute score diagnostic

Each slice has 52 held-out human-from-scratch translations across five shared directions, scored in QE mode. These are native scores without remapping. The difference between domain medians is a limited check of score comparability.

| Model | Human news median | Human software median | Absolute median gap ↓ |
|---|---:|---:|---:|
| Kiwi | 0.505 → 0.560 | 0.713 → 0.674 | 0.208 → 0.115 |
| Kiwi-XL | 0.396 → 0.683 | 0.403 → 0.710 | 0.007 → 0.027 |
| Kiwi-XXL | 0.384 → 0.572 | 0.605 → 0.689 | 0.221 → 0.117 |
| XCOMET-XL | 0.400 → 0.538 | 0.731 → 0.699 | 0.331 → 0.162 |
| XCOMET-XXL | 0.247 → 0.657 | 0.559 → 0.648 | 0.312 → 0.009 |

## Reproducibility and scope

The prepared input hashes and domain manifests are recorded in [benchmark-manifest.json](benchmark-manifest.json). These are frozen-encoder adaptations rather than full retraining. The benchmark has one software block, documents vary in length, and reference-mode coverage differs from QE coverage. The cards report the measured results for each checkpoint and link to its upstream license.

| Model | Selected update | Matched native score checks | Maximum absolute error |
|---|---:|---:|---:|
| Kiwi | 480 | 144 | 0.000488 |
| Kiwi-XL | 480 | 72 | 0.000488 |
| Kiwi-XXL | 30 | 48 | 0.000488 |
| XCOMET-XL | 480 | 48 | 0.000488 |
| XCOMET-XXL | 480 | 48 | 0.000488 |

## Extended evaluation

See the [evaluation commands](README.md#reproduce-the-extended-evaluation) to score the checkpoints and regenerate the tables.

The original release tables above use scores recorded during model export. The tables below use fresh Eole inference on the exported FP16 models and the original Unbabel regression heads with the same frozen backbones. Small differences from the release are visible in the [side-by-side checks](evaluation/holdouts.csv). [MetricX-24 Hybrid Large v2p6](https://huggingface.co/eole-nlp/metricx-24-hybrid-large-v2p6-eole/tree/64f0e8e48ff3bc9b00220b353652c226ae363b42) ran in FP32 on WMT26 only, without adaptation.

**The choice of measure changes the conclusion.** On WMT26 software with a reference, adapted XCOMET-XXL agreed with human preferences on 68.74% of eligible pairs, compared with 68.09% for MetricX. When selecting just one output per source, MetricX obtained a higher mean human rating (75.40 vs. 70.89). These are point estimates on the available candidates.

### Reading the tables

- **Agreement** counts correct same-source pairwise preferences. Identical translations and human ties are excluded. A metric tie earns half credit.
- **Spearman, Pearson and Kendall τ-b** compare segment scores with human ratings across all outputs within a language direction, including comparisons across sources.
- **Top-1** is the mean human rating of the metric’s first choice among WMT system outputs. Sources with fewer than two distinct translations are excluded. Tied winners share equal weight. WMT26 uses cESA (up to 100), WMT22 uses MQM (up to 0). Compare within a test and mode.
- Each direction has equal weight. Higher is better in every column. MetricX errors are negated for ranking and correlation. Arrows indicate original → adapted. QE means no reference. Reference and QE coverage differ on WMT26.

### WMT26 news

**Without a reference** · 6,658 outputs · 325 sources for top-1

| Model | Agreement | Spearman | Pearson | Kendall τ-b | Top-1 |
|---|---:|---:|---:|---:|---:|
| Kiwi | 60.50% → 60.96% | 0.288 → 0.297 | 0.345 → 0.336 | 0.208 → 0.214 | 62.84 → 63.70 |
| Kiwi-XL | 59.80% → 60.86% | 0.302 → 0.319 | 0.356 → 0.350 | 0.218 → 0.231 | 63.28 → 64.71 |
| Kiwi-XXL | 62.45% → 62.36% | 0.318 → 0.320 | 0.381 → 0.379 | 0.233 → 0.233 | 66.06 → 66.89 |
| XCOMET-XL | 59.03% → 58.91% | 0.305 → 0.311 | 0.315 → 0.329 | 0.219 → 0.223 | 62.78 → 64.92 |
| XCOMET-XXL | 61.62% → 62.65% | 0.359 → 0.373 | 0.373 → 0.380 | 0.262 → 0.269 | 64.53 → 67.11 |
| MetricX-24 Large | 60.64% | 0.314 | 0.371 | 0.229 | 61.97 |

**With a reference** · 3,236 outputs · 160 sources for top-1

| Model | Agreement | Spearman | Pearson | Kendall τ-b | Top-1 |
|---|---:|---:|---:|---:|---:|
| XCOMET-XL | 62.46% → 62.70% | 0.316 → 0.342 | 0.292 → 0.322 | 0.228 → 0.245 | 61.68 → 64.15 |
| XCOMET-XXL | 63.67% → 66.00% | 0.334 → 0.376 | 0.341 → 0.383 | 0.245 → 0.275 | 61.65 → 65.22 |
| MetricX-24 Large | 65.21% | 0.389 | 0.429 | 0.289 | 62.29 |

### WMT26 software

**Without a reference** · 5,537 outputs · 327 sources for top-1

| Model | Agreement | Spearman | Pearson | Kendall τ-b | Top-1 |
|---|---:|---:|---:|---:|---:|
| Kiwi | 60.29% → 61.18% | 0.281 → 0.304 | 0.506 → 0.504 | 0.209 → 0.226 | 73.47 → 73.98 |
| Kiwi-XL | 60.37% → 61.51% | 0.217 → 0.310 | 0.337 → 0.436 | 0.168 → 0.235 | 71.41 → 73.17 |
| Kiwi-XXL | 64.64% → 64.73% | 0.339 → 0.345 | 0.563 → 0.563 | 0.254 → 0.258 | 76.78 → 77.29 |
| XCOMET-XL | 58.63% → 59.36% | 0.348 → 0.335 | 0.501 → 0.495 | 0.261 → 0.248 | 71.06 → 71.71 |
| XCOMET-XXL | 59.84% → 61.98% | 0.285 → 0.343 | 0.493 → 0.491 | 0.215 → 0.256 | 70.22 → 71.90 |
| MetricX-24 Large | 62.01% | 0.350 | 0.523 | 0.258 | 72.97 |

**With a reference** · 2,475 outputs · 175 sources for top-1

| Model | Agreement | Spearman | Pearson | Kendall τ-b | Top-1 |
|---|---:|---:|---:|---:|---:|
| XCOMET-XL | 62.48% → 65.76% | 0.440 → 0.444 | 0.537 → 0.556 | 0.330 → 0.334 | 70.13 → 71.82 |
| XCOMET-XXL | 63.23% → 68.74% | 0.369 → 0.398 | 0.534 → 0.529 | 0.282 → 0.302 | 69.90 → 70.89 |
| MetricX-24 Large | 68.09% | 0.444 | 0.574 | 0.334 | 75.40 |

### WMT22 MQM news

The [MT Metrics Eval archive](https://data.statmt.org/wmt26/mt-metrics-eval-v2.tgz) provides the WMT22 news segments with MQM scores. Reference A was excluded from the candidates in both modes. The 15 systems per direction cover 300 English–German, 300 English–Russian and 505 Chinese–English sources.

**Without a reference** · 16,575 outputs · 1,105 sources for top-1

| Model | Agreement | Spearman | Pearson | Kendall τ-b | Top-1 |
|---|---:|---:|---:|---:|---:|
| Kiwi | 64.10% → 64.02% | 0.459 → 0.468 | 0.493 → 0.504 | 0.346 → 0.353 | -1.630 → -1.636 |
| Kiwi-XL | 64.62% → 64.62% | 0.483 → 0.503 | 0.506 → 0.539 | 0.363 → 0.380 | -1.623 → -1.725 |
| Kiwi-XXL | 65.45% → 65.45% | 0.488 → 0.488 | 0.494 → 0.493 | 0.367 → 0.368 | -1.560 → -1.559 |
| XCOMET-XL | 62.28% → 62.62% | 0.499 → 0.499 | 0.568 → 0.542 | 0.383 → 0.377 | -1.738 → -1.763 |
| XCOMET-XXL | 66.32% → 66.88% | 0.519 → 0.515 | 0.584 → 0.556 | 0.403 → 0.392 | -1.543 → -1.466 |

**With a reference** · 16,575 outputs · 1,105 sources for top-1

| Model | Agreement | Spearman | Pearson | Kendall τ-b | Top-1 |
|---|---:|---:|---:|---:|---:|
| XCOMET-XL | 66.94% → 67.41% | 0.548 → 0.543 | 0.610 → 0.588 | 0.421 → 0.414 | -1.362 → -1.359 |
| XCOMET-XXL | 69.47% → 70.44% | 0.560 → 0.540 | 0.612 → 0.581 | 0.433 → 0.413 | -1.283 → -1.293 |

### Reproducing XCOMET Table 1

The published values below come from [Table 1](https://arxiv.org/pdf/2310.10482#page=7). The full scores use the original heads with references. Span-only scores correspond to the rows labelled MQM in the paper. These comparisons use Eole inference and do not replicate the paper’s Perm-Both significance tests.

| Score | Pearson, paper → Eole | Kendall τ-b, paper → Eole |
|---|---:|---:|
| XCOMET-XL full | 0.607 → 0.610 | 0.420 → 0.421 |
| XCOMET-XL span only | 0.514 → 0.504 | 0.402 → 0.397 |
| XCOMET-XXL full | 0.609 → 0.612 | 0.432 → 0.433 |
| XCOMET-XXL span only | 0.525 → 0.520 | 0.395 → 0.393 |

The [per-direction comparisons](evaluation/paper.csv) include differences from the published results. As a [subset check](evaluation/controls.csv), the archived BLEURT-20 scores reproduce all six direction-level correlations to three decimals. The archived COMET-22 scores differ from the paper.

Both adapted XCOMET models improve WMT22 reference-based pairwise agreement while scoring lower on all three correlations. For XL the top-1 MQM rating changes by just +0.003. Choosing between translations of the same source and comparing quality across different sources test different capabilities.

### Score parity and throughput

This separate benchmark compares Eole with the upstream implementations on the first 512 WMT19 English–German segments translated by TranslateGemma-4B. Both engines ran in eager mode with FP32 arithmetic, batch size 32 and an RTX 5090. Throughput includes tokenization and score transfer over three passes after one warmup batch. A difference of 0.0 means every segment score matched.

| Model | Mean absolute difference | Maximum absolute difference | Upstream segments/s | Eole segments/s |
|---|---:|---:|---:|---:|
| COMET-22 DA | 0.0 | 0.0 | 321.1 | 326.4 |
| COMETKiwi-22 DA | 0.0 | 0.0 | 501.0 | 521.0 |
| XCOMET-XL | 0.0 | 0.0 | 15.0 | 15.2 |
| MetricX-24 Large, reference | 0.00000066 | 0.00000620 | 202.4 | 226.6 |
| MetricX-24 Large, QE | 0.00000054 | 0.00000525 | 310.7 | 360.4 |

[FP32 and BF16 measurements](evaluation/parity.csv) use unbabel-comet 2.2.7 and the [Google MetricX implementation](https://github.com/google-research/metricx/tree/fc4978eb) with Transformers 4.40.2. Both MetricX engines used the same BF16 checkpoint. The benchmark used [PR #611](https://github.com/eole-nlp/eole/pull/611) at c6fe8da9 with a local autocast fix. No compilation speedup was measured.

### Per-direction data and uncertainty

The extended WMT evaluation used Eole revision `24df9c5fa5b79d2a397287f164c9217c3ff9d71e`. In the CSVs, `paper` denotes WMT22 news, `news` and `software` denote WMT26, `lp` identifies the language direction and `macro` is the equal-weight average. `n` counts outputs. Agreement is a fraction in the CSVs.

- [COMET family scores](evaluation/results.csv) include original (`old`), adapted (`new`), XCOMET span-only (`span`) and adapted minus original (`delta`). For Czech–Vietnamese news in QE mode, XXL span-only scores were constant. The corresponding direction and macro correlations are undefined.
- [Top-1 ratings](evaluation/winners.csv) include the best available human score (`max`) and expected rating under uniform candidate selection (`mean`).
- [MetricX with reference](evaluation/metricx-ref.csv) and [MetricX without reference](evaluation/metricx-qe.csv) report top-1 ratings as `winner`.
- [Pearson diagnostics](evaluation/diagnostics.csv) separate variation within and between sources for the original reference-based XCOMET scores. The two covariance contributions normalized by the overall standard deviations sum to Pearson. The two correlations do not.

The 95% percentile intervals use paired bootstrap samples of sources within each direction, retaining all outputs together. There were 1,000 draws for score differences (`delta_low`, `delta_high`) and 2,000 for top-1 differences (`low`, `high`). These exploratory intervals condition on the sampled documents and directions. They do not measure variation across new documents or adjust for multiple comparisons.

For example, the XCOMET-XXL improvement in reference-based software agreement was 5.52 percentage points (95% interval +3.02 to +8.41). For XL on reference-based news, the gain was 0.24 points (−1.59 to +2.06). In QE mode on news, the average human rating of XXL’s selected translations increased by 2.57 points (+0.64 to +4.65).
