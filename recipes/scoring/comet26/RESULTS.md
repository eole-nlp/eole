# COMET-26 release results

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
