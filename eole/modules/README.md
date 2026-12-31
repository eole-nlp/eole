# eole.modules — layout and layering

Model building blocks, grouped by concern. Import from the subpackage
directly (e.g. `from eole.modules.moe.moe import MoE`).

```
eole/modules/
├── alignment/     heads (CTC and mel-frame word boundary projections)
├── vad/           frame-level voice activity detectors (VADBase, SileroVAD)
├── attention/     multi_headed_attn, rope, rmsnorm, relative/alibi_position_bias,
│                  global_attention, conv_multi_step_attention, fp8_kv, prefill_cache
├── mlp/           transformer_mlp, embeddings, estimator, representation, contextgate, lora
├── moe/           moe (layer), expert_execution (ExpertExecutor interface + registry),
│                  moe_quant_utils, fused_moe_marlin, cached_experts, expert_cache,
│                  host_experts, hybrid_experts, hybrid_graph, expert_placement, block_float_experts
├── quant/         autoround/awq/bnb/gguf/compressed_float_linear, marlin_*, int8_gemv,
│                  dense_quantization, quantization_loading, quantization_selection,
│                  vocabulary_quantization, and the QUANT_BACKENDS registry (__init__.py)
├── speculation/   mtp, dflash2, dspark (draft heads)
├── looped/        looped_transformer, decode_kernels (block-residual looped decoder + native decode kernels)
├── gdn/           kernels.py (fast paths + PyTorch
│                  reference kernels + dispatch + gated RMSNorm), layer.py (the
│                  GatedDeltaNet module), gdn_ab.py (Triton ABI glue)
└── legacy/        stacked_rnn, weight_norm, sparse_activations, sparse_losses
```

## Layering rules

Data flows through a decoder layer roughly as:

```
attention/ (self/cross attention, KV caches)  →  mlp/ or moe/ (feed-forward)
                                               →  speculation/ (draft heads)
gdn/ (linear attention) replaces attention/ in hybrid layers
quant/ swaps nn.Linear for a quantized backend at load time (registry in quant/__init__.py)
```

- **alignment/** projects encoder states into CTC logits and word boundary scores.
  `eole/predict/alignment/` turns these scores into word timings.
- **vad/** scores speech at regular sample intervals. `eole/data/audio/vad.py`
  applies thresholds, duration limits and padding to produce speech intervals.
- **attention/, mlp/, gdn/** are the compute primitives — no checkpoint-format knowledge.
- **moe/** owns routing *and* execution: `MoE` routes and combines; an `ExpertExecutor`
  backend (registry: `EXPERT_EXECUTORS` in `moe/expert_execution.py`, keyed by
  `moe_expert_backend`) runs the routed experts. Add a backend by registering a factory.
- **quant/** owns weight-format replacement, selected by `quant_type` through
  `QUANT_BACKENDS` in `quant/__init__.py` (`apply_quant_backend`, called from
  `Model.maybe_quantize`). Add a format by registering a handler.
- **speculation/** defines draft heads. Their graph adapters live in `predict/speculation/`.
- **legacy/** is kept for the RNN/CNN/scorer training paths; new inference code
  should not add files here.

## modules/ vs utils/

- `eole/modules/` = things that live **inside a model** (nn.Modules, kernels called
  by layers, executor/quant registries used at load time).
- `eole/utils/` provides shared infrastructure such as logging and distributed operations.
- `decoders/decoder_graph.py` captures and replays decoder calls. Per-layer graph
  pools for hybrid expert execution live in `modules/moe/hybrid_graph.py`.

Place layers and their kernels in the corresponding `modules/` subpackage.
Keep inference setup in `predict/` and training policy in `training/`.
Reserve `utils/` for shared helpers that can depend on `config`, `constants`
and other utilities within Eole.
