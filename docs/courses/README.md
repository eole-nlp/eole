---
sidebar_position: 0
description: Educational documents that teach Eole by building and reading code.
---

# Eole courses

Start with the model if you’re learning Transformers. Start with the codebase
if you already know the architecture and want to contribute to Eole.

1. **[The Annotated Transformer, with Eole](annotated_transformer.md)** —
   rebuild the 2017 Transformer from scratch in runnable PyTorch (attention,
   embeddings, positional encoding, stacks, training machinery), train it on a
   tiny copy task, and see at each step **where the concept lives in Eole**
   and how the production version differs (pre-norm, RoPE, SDPA, KV cache,
   gated MLPs…). The document runs top-to-bottom and regenerates its own
   figures, including attention visualizations of the trained model.
2. **[The Annotated Eole](annotated_eole.md)** — the next step: a guided tour
   of the actual codebase, class by class — data pipeline, model assembly,
   training loop, inference and beam search. Each chapter links to source
   files and names the classes and functions to look up.

Corrections and extensions are welcome.
