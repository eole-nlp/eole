---
sidebar_position: 3
description: How to weight datasets to under/oversample on the fly.
---

# Dataset Weighting

Each training corpus has a `weight`. The default weighted mixer takes that many
examples from each corpus per cycle and restarts a corpus iterator at exhaustion.
Weights control the input mix before length bucketing and batching. A 7:3 mix
therefore does not mean every batch contains seven examples from the first corpus
and three from the second.

### Example

In the following example, we will sequentially sample 7 examples from *corpus_1*, and 3 examples from *corpus_2*, and so on:

```yaml
# your_config.yaml


# Corpus opts:
data:
    corpus_1:
        path_src: toy-ende/src-train1.txt
        path_tgt: toy-ende/tgt-train1.txt
        weight: 7
    corpus_2:
        path_src: toy-ende/src-train2.txt
        path_tgt: toy-ende/tgt-train2.txt
        weight: 3
    valid:
        path_src: toy-ende/src-val.txt
        path_tgt: toy-ende/tgt-val.txt

```