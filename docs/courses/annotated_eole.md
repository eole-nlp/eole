---
sidebar_position: 2
description: A guided tour of the Eole codebase — data pipeline, model assembly, training loop, inference and beam search — class by class, with examples from the source.
---

# The Annotated Eole

> Follow a sentence pair from the data loader through training, then trace
> how the trained model translates a new sentence. Open the linked files
> alongside the examples to see how Eole implements each step.
>
> **Previous course:** [The Annotated Transformer, with Eole](annotated_transformer.md)
> rebuilds the Transformer from scratch and maps each concept here.

## 0. How to read this document

- **Finding the code.** Paths are relative to `eole/` unless otherwise
  indicated. Use your editor’s symbol search to jump to each class or function.
  The examples condense the implementation, omitting branches and details
  such as docstrings. They are reading aids, not standalone programs.
- **Shapes** are written as `(B, S, C)` etc. — see the notation table below.
- The document follows one concrete thread: **a tiny Transformer
  encoder–decoder trained on parallel sentences, then used to translate**.
  Decoder-only (LM) differences are pointed out where they matter.
- Eole is a large toolkit (vision, audio, MoE, quantization, speculative
  decoding, scoring models…). Those are mapped in [Chapter 13](#13-what-we-skipped)
  rather than annotated inline.
- For the package-level map and layering rules, read
  [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) first or alongside; this
  document zooms into the code, that one zooms out.

---

## 1. The big picture

Eole is an open language-modeling toolkit built on PyTorch, originally spun
off from OpenNMT-py. It trains, fine-tunes, evaluates and serves **encoder**,
**decoder** and **encoder–decoder** models.

The codebase is organized in layers (imports point downward):

| Layer | Packages | Owns |
|---|---|---|
| Schema | `eole/config/`, [`eole/constants.py`](../../eole/constants.py) | Pydantic config classes, enums, defaults |
| Blocks | `eole/modules/`, `eole/encoders/`, `eole/decoders/`, `eole/adapters/` | `nn.Module`s: attention, MLP, MoE, norms, stacks |
| Model | `eole/models/` | Assembles blocks into a model; checkpoints; `for_training` / `for_inference` |
| Data | `eole/inputters/`, `eole/transforms/`, `eole/scorers/` | Corpora → transform pipe → numericalized batches |
| Execution | `eole/training/`, `eole/predict/` | Training loop, inference engines, decoding |
| Interfaces | `eole/api/`, `eole/bin/`, `eole/server/` | Python API, CLI, HTTP |

Two end-to-end traces anchor everything that follows.

**Training** (`eole train -config recipe.yaml`):

```
bin/run/train.py → training/launcher.py → training/worker.py → training/trainer.py
                                                                │
                          inputters/ + transforms/ ──→ batches ─┤
                          models/model.py ────────────→ forward ─┤
                          training/loss.py + training/optimizers.py ───┘
```

**Inference** (`eole predict` / `eole serve`):

```
predict/engine.py → build_predictor → Translator (enc-dec) or GeneratorLM (decoder-only)
                       │
                       ├─ inputters/ ──→ prompt tensors
                       ├─ models/model.py ──→ encoder / decoder / generator
                       └─ decode_strategy.py / beam_search.py / greedy_search.py ──→ tokens
```

---

## 2. Notation

| Symbol | Meaning | Typical value |
|---|---|---|
| `B` | batch size (× beams/paths at inference) | 64 |
| `S` | source sequence length | varies |
| `T` | target sequence length | varies |
| `C` | `hidden_size` (model dimension) | 512 |
| `H` | number of query heads (`heads`) | 8 |
| `K` | number of key/value heads (`heads_kv`) | 8 (MHA), 1 (MQA), 2/4 (GQA) |
| `D` | `dim_per_head` | `C // H` |
| `F` | `transformer_ff` (FFN inner dimension) | 2048 |
| `V` | vocabulary size | 32768 |

Two mask conventions coexist and are a classic source of confusion:

- **At the model boundary**, padding masks are `True = pad`:
  `src.eq(self.src_pad_idx)`.
- **Inside attention**, masks are inverted to `True = attend`:
  the encoder does `attn_mask = ~pad_mask`, and the manual attention path
  fills disallowed scores with `torch.finfo(scores.dtype).min`.

---

## 3. From text to tensors: the data pipeline

**Source**

- [`inputters/text_corpus.py::ParallelCorpusIterator`](../../eole/inputters/text_corpus.py)
- [`inputters/dynamic_iterator.py::DynamicDatasetIter.batch_iter`](../../eole/inputters/dynamic_iterator.py)
- [`inputters/text_utils.py::Numericalizer._handle_decoder`](../../eole/inputters/text_utils.py)
- [`transforms/transform.py::TransformPipe`](../../eole/transforms/transform.py)

Before any matrix multiplication, a raw line of text must become a padded
tensor of token IDs. The journey has five stages:

```
ParallelCorpus            raw lines  → {"src": str, "tgt": str, "sco": float}
ParallelCorpusIterator    adds corpus metadata (cid, line number), empty-line policy
WeightedMixer /           mixes several corpora (weighted round-robin for training,
SequentialMixer           sequential for validation/inference)
DynamicDatasetIter        buckets raw examples, then per bucket:
  ├─ transform_bucket     TransformPipe.batch_apply (normalize, tokenize, filter, noise)
  ├─ clean_example        wraps tokens into {"src": {"src": [...]}} dicts
  ├─ Numericalizer        tokens → IDs, adds BOS/EOS/decoder-start per model type
  ├─ sort by length       ascending (src_len, tgt_len)
  └─ batch_iter           dynamic batching ("sents" or "tokens" budget)
tensorify                 pad_sequence → torch.long tensors + lengths + metadata
```

Two details worth knowing early:

**Tokenization is a transform, not a hard-coded phase.** Transforms register
themselves with `@register_transform("name")` and run in the order listed in
the corpus config. `FilterTooLongTransform`, for instance, asserts it runs
*after* a tokenizer — its whole `apply` ([`eole/transforms/misc.py`](../../eole/transforms/misc.py)):

```python
def apply(self, example, is_train=False, stats=None, **kwargs):
    """Return None if too long else return as is."""
    assert isinstance(example["src"], list), "FilterTooLongTransform needs to be set after the Tokenizer"
    if len(example["src"]) > self.src_seq_length or (
        example["tgt"] is not None and len(example["tgt"]) > self.tgt_seq_length - 2
    ):
        if stats is not None:
            stats.update(FilterTooLongStats())
        return None
    else:
        return example
```

Returning `None` is how a transform filters an example out of the pipe.

**Numericalization is architecture-aware.** `Numericalizer` (`text_utils.py`)
adds special tokens differently per model type. For a decoder-only model with a
prompt/response example, it builds the shifted pair in one shot
(`Numericalizer._handle_decoder`): with `start=2`, `eos=3`, prompt `[10, 11]` and
response `[20, 21]`:

```
full:        [2, 10, 11, 20, 21, 3]
src_ids:     [2, 10, 11, 20, 21]       # full[:-1]  → decoder input
tgt_ids:     [10, 11, 20, 21, 3]       # full[1:]   → loss target
prefix_len:  3                          # prompt length incl. decoder-start
```

**Dynamic batching.** In `batch_type="tokens"` mode, the budget test is
`num_sents * max_len` — sentences times the longest single side in the batch —
not the sum of actual token counts (`_calculate_batch_size` in `dynamic_iterator.py`). Padding is
done with `pad_sequence`; left padding (used for decoder-only generation) is
implemented by flipping sequences before and after padding
([`eole/inputters/text_utils.py`](../../eole/inputters/text_utils.py), docstring omitted):

```python
def _create_padded_tensor(sequences, pad_idx, device, left_pad=False):
    ...
    # Convert to tensors, flip if left padding
    if left_pad:
        tensors = [torch.tensor(seq, dtype=torch.long, device=device).flip(dims=[0]) for seq in sequences]
    else:
        tensors = [torch.tensor(seq, dtype=torch.long, device=device) for seq in sequences]

    # Pad sequences
    padded = pad_sequence(tensors, batch_first=True, padding_value=pad_idx)

    # Flip back if left padding
    if left_pad:
        padded = padded.flip(dims=[1])

    return padded
```

The iterator yields `(batch_dict, bucket_idx)` where `batch_dict` holds `src`
`(B, S)`, `srclen` `(B,)`, optional `tgt` `(B, T+1)`, `tgtlen`, `prefix_len`,
`align`, `images`, etc. Training always right-pads; left padding is an
inference-time option.

---

## 4. Embeddings

**Source**

- [`modules/mlp/embeddings.py::Embeddings.forward`](../../eole/modules/mlp/embeddings.py)

`Embeddings` maps token IDs `(B, T)` to vectors `(B, T, C)`. Its constructor
creates the word embedding table and, depending on
`position_encoding_type`, either a positional module or nothing at all
(`embeddings.py`):

```python
self.embeddings = skip_init(
    nn.Embedding,
    num_embeddings=word_vocab_size,
    embedding_dim=word_vec_size,
    padding_idx=word_padding_idx,
    sparse=sparse,
)

self.dropout = nn.Dropout(p=dropout)
...
if self.position_encoding_type == PositionEncodingType.Learned:
    self.pe = nn.Embedding(n_positions, word_vec_size)
    self.past_length = 0
elif self.position_encoding_type in [
    PositionEncodingType.SinusoidalInterleaved,
    PositionEncodingType.SinusoidalConcat,
]:
    self.pe = PositionalEncoding(word_vec_size, position_encoding_type)
else:
    # Rotary, Alibi, Relative are handled in MHA
    pass
```

Note the comment in the `else` branch: **Rotary, Alibi and Relative position
representations do not live in the embedding module at all** — they are applied
inside attention, to the projected queries and keys (Chapter 6). Only learned
and sinusoidal positions are added here, in `forward`
(`embeddings.py`, abridged):

```python
def forward(self, source, step=None):
    ...
    emb = self.embeddings(source)
    if self.position_encoding_type == PositionEncodingType.Learned:
        if step == 0 or step is None:
            # reset
            self.past_length = 0
        position_ids = torch.arange(
            self.past_length,
            source.size(-1) + self.past_length,
            dtype=torch.long,
            device=source.device,
        )
        position_ids = position_ids.unsqueeze(0) + self.position_shift
        position_emb = self.pe(position_ids)
        emb += position_emb
        ...
    elif self.position_encoding_type in [
        PositionEncodingType.SinusoidalInterleaved,
        PositionEncodingType.SinusoidalConcat,
    ]:
        emb = self.pe(emb, (step or 0) + (self.position_shift or 0))

    if self.normalize:
        normalizer = torch.tensor(self.word_vec_size**0.5, dtype=emb.dtype, device=emb.device)
        emb = emb * normalizer

    if self.dropout_p > 0:
        return self.dropout(emb)
    else:
        return emb
```

For learned positions, `past_length` tracks how much sequence has already been
embedded, so incremental decoding picks up at the right offset. The sinusoidal
variant is the classic one from the paper. `PositionalEncoding` precomputes a
`(max_len, 1, dim)` buffer of sines and cosines; its `forward`
(`embeddings.py`, docstring omitted) also performs the `√C` scaling of
the token vectors:

```python
def forward(self, emb, step=None):
    ...
    pe = self.pe.transpose(0, 1)  # (batch x len x dim)
    emb = emb * math.sqrt(self.dim)
    step = step or 0
    if pe.size(1) < step + emb.size(1):
        raise SequenceTooLongError(
            f"Sequence is {emb.size(1) + step} but PositionalEncoding is"
            f" limited to {self.pe.size(1)}. See max_len argument."
        )
    emb = emb + pe[:, step : emb.size(1) + step, :]

    return emb
```

Two variants exist: `SinusoidalInterleaved` (sin on even channels, cos on odd)
and `SinusoidalConcat` (all sines then all cosines). A `RobertaEmbeddings`
class (`embeddings.py`) reproduces the Fairseq-style word + position +
token-type sum for RoBERTa-shaped encoders.

---

## 5. Multi-head attention

**Source**

- [`modules/attention/multi_headed_attn.py::MultiHeadedAttention._compute_attention`](../../eole/modules/attention/multi_headed_attn.py)

This is the heart of the model. Three classes share one implementation:

| Class | Role |
|---|---|
| `MultiHeadedAttention` | Base: projections, head reshaping, SDPA/manual attention, output projection |
| `SelfMHA` | Self-attention: `key = value = query = x`; owns the KV cache and RoPE/relative/Alibi position logic |
| `ContextMHA` | Cross-attention: `key = value = enc_out`, `query =` decoder state; caches encoder K/V once |

There are no separate MQA/GQA classes — they are **configurations** of the same
class: `heads_kv == heads` is ordinary MHA, `heads_kv == 1` is multi-query
attention, `1 < heads_kv < heads` is grouped-query attention.

### 5.1 Projections

The constructor builds four `nn.Linear` layers (via `skip_init`, with weight
initialization deferred to `init_weights` or a checkpoint)
(`multi_headed_attn.py`, abridged):

```python
self.linear_keys = skip_init(
    nn.Linear,
    in_features=model_config.hidden_size,
    out_features=self.dim_per_head * self.heads_kv // self.parallel_gpu,
    bias=model_config.add_key_bias if model_config.add_key_bias is not None else model_config.add_qkvbias,
)
self.linear_values = skip_init(
    nn.Linear,
    in_features=model_config.hidden_size,
    out_features=self.dim_per_head * self.heads_kv // self.parallel_gpu,
    bias=model_config.add_qkvbias,
)
# When q_gating is enabled the projection is doubled: first half is the
# actual query, second half is the gate.
q_out_features = self.dim_per_head * self.heads // self.parallel_gpu
if self.q_gating:
    q_out_features *= 2
self.linear_query = skip_init(
    nn.Linear,
    in_features=model_config.hidden_size,
    out_features=q_out_features,
    bias=model_config.add_qkvbias,
)
...
self.final_linear = skip_init(
    nn.Linear,
    in_features=self.dim_per_head * self.heads // self.parallel_gpu,
    out_features=model_config.hidden_size,
    bias=model_config.add_final_linear_bias,
)
```

Key and value projections are `K * D` wide, the query projection is `H * D`
wide — that asymmetry is exactly what makes GQA/MQA possible. When
`parallel_gpu > 1` (tensor parallelism), each width is divided by the number of
partitions and the final output is combined with an `all_reduce`.

### 5.2 Head reshaping

Tensors flow as `(B, L, C)` and are split into heads with two tiny helpers
(`multi_headed_attn.py`):

```python
def bld_to_blhd(x: Tensor, dim_per_head: int) -> Tensor:
    """[batchsize x length x modeldim]
    -> [batchsize x length x heads x dimperhead]
    """
    x_0, x_1, _ = x.size()
    return x.view(x_0, x_1, -1, dim_per_head)


def blhd_to_bld(x: Tensor) -> Tensor:
    """[batchsize x length x heads x dimperhead]
    -> [batchsize x length x modeldim]
    """
    x_0, x_1, x_2, x_3 = x.size()
    return x.reshape(x_0, x_1, x_2 * x_3)
```

### 5.3 Preparing Q, K, V

`_prepare_inputs` (`multi_headed_attn.py`) applies the projections,
reshapes to `(B, L, heads, D)`, applies optional Q/K/V norms, and applies RoPE
to Q and K when configured. For self-attention, `SelfMHA.forward` calls it with
the same tensor three times (`multi_headed_attn.py`, abridged):

```python
hidden = query
key, value, query = super()._prepare_inputs(
    query,
    query,
    query,
    position_embeddings=position_embeddings,
    pos_ids_2d=pos_ids_2d,
)
```

For cross-attention, `ContextMHA.forward` passes
`(key=enc_out, value=enc_out, query=norm_query)` instead.

### 5.4 The attention computation: two paths

`_compute_attention` (`multi_headed_attn.py`) has a **fast path** and a
**manual path**:

- **Fast path** — non-CPU tensors, no attention weights requested, and position
  type other than Relative/Alibi: delegate to PyTorch's fused
  `scaled_dot_product_attention` via the `eole.ops._sdpa` wrapper, which
  transposes `(B, L, H, D) → (B, H, L, D)` and back. GQA is handled natively
  with `enable_gqa=True`, avoiding materializing repeated K/V heads.
- **Manual path** — CPU, `return_attn=True`, or Relative/Alibi positions:
  explicit `QKᵀ`, positional bias, masking, float32 softmax, and `attn @ V`.
  When GQA is used here, K/V heads are explicitly repeated `H // K` times
  first.

The manual path, abridged (`multi_headed_attn.py`):

```python
# Scale Q before Q·Kᵀ (to prevent fp16 overflow)
scores = torch.matmul(
    query.transpose(1, 2) * scale,
    key.transpose(1, 2).transpose(2, 3),
)
...
scores = scores.float()

if attn_mask is not None:
    ...
    # now mask and scores have the same shape
    scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)

# 3) Apply attention dropout and compute context vectors.
attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
drop_attn = self.dropout(attn) if self.dropout_p > 0 else attn

attn_output = torch.matmul(drop_attn, value.transpose(1, 2)).transpose(1, 2)
...
context = blhd_to_bld(attn_output)
...
attn_output = self.maybe_ckpt(self.final_linear, context)
```

Note the scale is applied to Q **before** the matmul, scores are cast to
float32, and the softmax is also float32 before casting back — small details
that matter for fp16 training stability. The elided region between the matmul
and `scores.float()` is where relative-position biases and Alibi penalties are
added to the scores.

### 5.5 Self-attention with a KV cache

At inference, `SelfMHA` owns `kcache`/`vcache` buffers. On each decode step the
new K/V are written at absolute cache positions, then attention runs over the
whole cache (`multi_headed_attn.py`):

```python
def _update_cache_w_inputs(
    self,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cache_seqlens: Tensor,
    cache_slice: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compile-friendly cache update without graph breaks."""
    self.kcache[:, cache_slice, :, :] = key
    self.vcache[:, cache_slice, :, :] = value

    return (self.kcache, self.vcache, query)
```

With FlashAttention available, a faster path calls `flash_attn_with_kvcache`
directly, passing `causal=query.size(1) > 1` (multi-token prefill is causal, a
one-token decode step attends to the whole cached prefix).

`ContextMHA` caches differently: the encoder K/V are projected **once** when
the cache is initialized (`_prefill_cache(enc_out)`), and each decode step only
projects the new decoder query (`_prepare_inputs_w_cache`). The encoder output
is never recomputed during generation.

---

## 6. Position representations: RoPE and friends

**Source**

- [`modules/attention/rope.py::apply_rotary_emb`](../../eole/modules/attention/rope.py)
- [`modules/attention/relative_position_bias.py::compute_bias`](../../eole/modules/attention/relative_position_bias.py)
- [`modules/attention/alibi_position_bias.py::AlibiPositionalBias`](../../eole/modules/attention/alibi_position_bias.py)

Modern Eole models overwhelmingly use **Rotary Position Embedding (RoPE)**
instead of adding position vectors to embeddings. `build_rope` returns a
`RotaryPosition` module (or a `NoOpPosition` when RoPE is off)
(`rope.py`):

```python
def build_rope(model_config, mode="1d", variant="global", ctx_len=0):
    """Build RoPE with optional cuda acceleration."""
    if model_config.position_encoding_type == PositionEncodingType.Rotary:
        return RotaryPosition(model_config, mode=mode, variant=variant, ctx_len=ctx_len)
    else:
        return NoOpPosition()
```

`RotaryPosition` precomputes inverse frequencies
`inv_freq = 1 / (base ** (arange(0, rotary_dim, 2) / rotary_dim))` and a
`cos_sin` table indexed by absolute position. The encoder slices the first `S`
rows; the decoder indexes rows by absolute, cache-aware positions
(`pos_ids_1d = current_step + arange(S)`), which is what makes incremental
decoding consistent with a full-sequence forward.

The rotation itself is applied to the projected Q and K inside
`_prepare_inputs`. The PyTorch fallback path of `apply_rotary_emb`
(`rope.py`, abridged) shows the entire math — split each head into a
rotated prefix and a pass-through suffix, rotate pairs with cos/sin, recombine:

```python
Rd = cos_sin.size(-1)
q_rot, q_pass = query[..., :Rd], query[..., Rd:]
k_rot, k_pass = key[..., :Rd], key[..., Rd:]

# Reshape based on interleave mode
if interleave:
    # Split into pairs: (B, S, H, Rd) -> (B, S, H, Rd//2, 2)
    q1, q2 = q_rot.view(B, S, H, -1, 2).unbind(-1)
    k1, k2 = k_rot.view(B, S, Hk, -1, 2).unbind(-1)
else:
    # Split into halves
    half = Rd // 2
    q1, q2 = q_rot[..., :half], q_rot[..., half:]
    k1, k2 = k_rot[..., :half], k_rot[..., half:]
...
# Apply rotation (same formula for both modes)
qr = q1 * cos - q2 * sin
qi = q1 * sin + q2 * cos
kr = k1 * cos - k2 * sin
ki = k1 * sin + k2 * cos
...
return torch.cat((q_rotated, q_pass), dim=-1), torch.cat((k_rotated, k_pass), dim=-1)
```

When a CUDA extension is available and autograd is not needed, an in-place
fused kernel replaces this Python math. Variants in the same file cover
partial RoPE (`rotary_dim < D`), multidimensional/2D RoPE for vision-language
models, XD-RoPE, and LLaMA3/Gemma3 frequency scaling.

Two older schemes remain for compatibility, both applied in the **manual**
attention path as additive score terms: **relative position embeddings**
(Shaw et al.; bucketed per-head bias or relative key/value matmuls, in
`relative_position_bias.py`) and **Alibi** (fixed per-head distance penalties,
in `alibi_position_bias.py`).

---

## 7. The feed-forward block

**Source**

- [`modules/mlp/transformer_mlp.py::MLP.gated_forward`](../../eole/modules/mlp/transformer_mlp.py)

`MLP` is a two- or three-projection FFN. The constructor always builds
`gate_up_proj` (`C → F`) and `down_proj` (`F → C`); for gated activations
(`gated-silu`, `gated-gelu`, `gated-gelu-tanh`) it adds a separate `up_proj`
and switches `self.forward` to `gated_forward`
(`transformer_mlp.py`, abridged):

```python
def gated_forward(self, x):
    ...
    mlp_out = self.maybe_ckpt(self.gate_up_proj, x)
    mlp_out = self.activation(mlp_out)
    mlp_out.mul_(self.maybe_ckpt(self.up_proj, x))
    if self.dropout_p > 0:
        mlp_out = self.dropout_1(mlp_out)
    mlp_out = self.maybe_ckpt(self.down_proj, mlp_out)
    if self.dropout_p > 0:
        mlp_out = self.dropout_2(mlp_out)
    ...
    return mlp_out
```

In math: `MLP(x) = Down(Dropout₁(Act(Gate(x)) ⊙ Up(x)))` — the gated-silu form
is SwiGLU. The non-gated `simple_forward` is the classic
`Down(Dropout(Act(Gate(x))))`. Residual connections and norms are **not** in
`MLP`; they live in the encoder/decoder layers that call it. A `_fuse_gate()`
method can later concatenate gate/up into one projection for inference
efficiency, switching back to `simple_forward` with a fused activation.

---

## 8. The encoder

**Source**

- [`encoders/transformer.py::TransformerEncoderLayer.forward`](../../eole/encoders/transformer.py)
- [`encoders/transformer.py::TransformerEncoder.forward`](../../eole/encoders/transformer.py)

### 8.1 One encoder layer

`TransformerEncoderLayer` bundles `SelfMHA` (with `is_decoder=False`), an
`MLP`, dropout and norms. The default style (`encoder_layer_style="standard"`)
is **pre-norm**: each sublayer reads a normalized input and the residual wraps
the unnormalized branch output. The whole `forward`
(`transformer.py`, abridged):

```python
def forward(
    self,
    layer_in: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    position_embeddings: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ...
    if self.postnorm_style:
        attn_in = layer_in
    else:
        attn_in = self.input_layernorm(layer_in)
    self_attn, _ = self.self_attn(
        attn_in,
        attn_mask=attn_mask,
        position_embeddings=position_embeddings,
    )
    if self.dropout_p > 0:
        self_attn = self.dropout(self_attn)

    if self.postnorm_style and not self.ffn_layernorm:
        attn_out = self.attention_layer_norm(layer_in + self_attn)
        return self.output_layer_norm(attn_out + self.mlp(attn_out))

    ...
    if self.attention_scale is not None:
        self_attn = self_attn * self.attention_scale
    # apply residual
    self_attn.add_(layer_in)

    # prepare feed-forward input
    ff_in = self.post_attention_layernorm(self_attn) if not self.parallel_residual else attn_in

    # add residual after mlp
    update = self.mlp(ff_in)
    if self.mlp_scale is not None:
        update = update * self.mlp_scale
    return self_attn + update
```

Reading the default path as math, with `x` the layer input:

```
n = LayerNorm₁(x)                 # input_layernorm
a = Dropout(SelfMHA(n))           # self-attention sublayer
r = x + a                         # residual (in-place add_)
f = LayerNorm₂(r)                 # post_attention_layernorm
y = r + MLP(f)                    # FFN sublayer + residual
```

Three alternative layouts are selected by config, and the branches are visible
in the same function:

- **`postnorm` / `roberta` style**: `LayerNorm(x + Sublayer(x))` — norm after
  the residual, as in the original 2017 paper (the first branch above).
- **`parallel_residual=True`** (Phi style): the MLP reads the *same*
  normalized input as attention (`ff_in = attn_in`), so attention and FFN are
  parallel branches off one norm.
- **`ffn_layernorm=True`** (Gemma style): extra norms wrap the attention output
  before its residual and bracket the MLP (the elided branch).

Optional per-channel `layer_scale` parameters (`attention_scale`, `mlp_scale`,
initialized to ones) can scale each branch before its residual add.

### 8.2 The encoder stack

`TransformerEncoder` is a `ModuleList` of layers plus RoPE and an optional
final norm. Its `forward` (`transformer.py`, abridged) is short enough
to follow line by line:

```python
def forward(
    self, emb: torch.Tensor, pad_mask: Optional[torch.Tensor] = None, return_hidden_states: bool = False, **kwargs
) -> Union[Tuple[torch.Tensor, None], Tuple[torch.Tensor, None, list[torch.Tensor]]]:
    ...
    assert pad_mask is not None, "TransformerEncoder requires pad_mask"

    if self.rope.cos_sin is not None:
        position_embeddings = self.rope.cos_sin[: emb.size(1)]
    else:
        position_embeddings = None
    # Expand to (batch, 1, 1, maxlen) for broadcasting in attention
    pad_mask = pad_mask.unsqueeze(1)
    attn_mask = ~pad_mask

    hidden_states = [emb] if return_hidden_states else None
    for layer in self.transformer_layers:
        emb = layer(emb, attn_mask, position_embeddings=position_embeddings)
        if hidden_states is not None:
            hidden_states.append(emb)

    output = self.layer_norm(emb) if self.layer_norm is not None else emb
    ...
    return output, None
```

There is **no causal mask** in the encoder: the only mask removes source
padding (note the inversion `attn_mask = ~pad_mask`, from `True = pad` to
`True = attend`). The token embeddings are *not* owned by the encoder — the
model applies `src_emb` before calling it (Chapter 10). The return signature
`(enc_out, enc_final_hs)` is shared with RNN/CNN encoders; for the Transformer,
`enc_final_hs` is always `None`.

---

## 9. The decoder

**Source**

- [`decoders/transformer.py::TransformerDecoder._forward_eager`](../../eole/decoders/transformer.py)
- [`decoders/transformer_layer.py::TransformerDecoderLayer._forward_cross_attn`](../../eole/decoders/transformer_layer.py)
- [`decoders/attn_masks.py::AttnMaskMixin._causal_attn_mask`](../../eole/decoders/attn_masks.py)
- [`decoders/kv_cache.py::KVCacheMixin._init_cache`](../../eole/decoders/kv_cache.py)

### 9.1 One decoder layer

`TransformerDecoderLayer` (`transformer_layer.py`) adds a third sublayer —
**cross-attention** (`ContextMHA`) over the encoder output — when
`with_cross_attn` is set. The constructor also selects among several forward
layouts by assigning `self._forward`:

```
linear_attention (GatedDeltaNet)  → _forward_residual
ffn_layernorm (Gemma)             → _forward_ffn_layernorm
parallel_residual (Phi)           → _forward_parallel_residual
context_attn present (enc-dec)    → _forward_cross_attn
otherwise (decoder-only)          → _forward_residual
```

The self-attention phase is shared by all layouts (`_self_attention`,
`transformer_layer.py`, abridged):

```python
def _self_attention(self, layer_in, **kwargs):
    """Attention phase, shared with the hybrid decoder's GPU graph."""
    ...
    norm_layer_in = self.input_layernorm(layer_in)

    if self.layer_type == "linear_attention":
        self_attn = self.linear_attn(norm_layer_in, attn_mask=attn_mask)
        attns = None
    else:
        self_attn, attns = self.self_attn(
            norm_layer_in,
            attn_mask=attn_mask,
            return_attn=return_attn,
            position_embeddings=position_embeddings,
            cache_seqlens=cache_seqlens,
            cache_slice=cache_slice,
            pos_ids_2d=pos_ids_2d,
            ...
        )

    if self.dropout_p > 0:
        self_attn = self.dropout(self_attn)

    return norm_layer_in, self_attn, attns
```

For the standard **encoder–decoder** layout, `_forward_cross_attn`
(`transformer_layer.py`) chains the three pre-normed sublayers:

```python
def _forward_cross_attn(self, layer_in, norm_layer_in, self_attn, attns, **kwargs):
    """EncoderDecoder style"""
    enc_out = kwargs.pop("enc_out", None)
    src_pad_mask = kwargs.pop("src_pad_mask", None)
    ...
    self_attn.add_(layer_in)
    norm_query = self.precontext_layernorm(self_attn)
    ctx_attn, attns = self.context_attn(
        enc_out,
        enc_out,
        norm_query,
        # An all-valid source reaches us as None; without an explicit
        # mask SDPA can pick the Flash kernel for every decode step.
        attn_mask=None if src_pad_mask is None else ~src_pad_mask,
        return_attn=return_attn,
        cache_seqlens=cache_seqlens,
    )
    if self.dropout_p > 0:
        ctx_attn = self.dropout(ctx_attn)
    self_attn = self_attn + ctx_attn

    ff_in = self.post_attention_layernorm(self_attn)
    # we apply residual with un-normed
    return self_attn + self.mlp(ff_in), attns
```

As math, with `x` the layer input and `m` the encoder output:

```
r1 = x  + Dropout(SelfMHA(N1(x)))                       # masked self-attention
r2 = r1 + Dropout(ContextMHA(K=m, V=m, Q=N2(r1)))       # cross-attention
y  = r2 + MLP(N3(r2))                                   # feed-forward
```

Cross-attention has **no causal mask** — its mask only excludes source padding.
For decoder-only models, `_forward_residual` skips the middle sublayer:
`y = (x + SelfMHA(N1(x))) + MLP(N2(x + SelfMHA(N1(x))))`.

The same layer class is reused by the MTP (multi-token prediction) speculation
head, and can host a `MoE` instead of `MLP` when `num_experts > 0`.

### 9.2 Masks

`AttnMaskMixin` (`attn_masks.py`) builds every decoder mask. The training-time
causal mask (`_causal_attn_mask`, `attn_masks.py`, abridged):

```python
def _causal_attn_mask(self, tgt_pad_mask, prefix_len=None, use_sliding_window=True):
    B, _, seq_len = tgt_pad_mask.size()
    device = tgt_pad_mask.device
    MAX_T = seq_len if (self.training or self.dynamic_shapes) else self.kvcache_maxsize

    # Add triangular future_mask and pad_mask, result mask in (B, T, T).
    future_mask = torch.tril(
        torch.ones((MAX_T, MAX_T), device=tgt_pad_mask.device, dtype=torch.bool),
        diagonal=0,
    )
    if use_sliding_window and self.sliding_window > 0:
        ...
    future_mask = future_mask.unsqueeze(0).expand(B, -1, -1)  # (B, MAX_T, MAX_T)
    future_mask = future_mask[:, :seq_len, :]  # (B, seq_len, MAX_T)

    if self.LM_type == "prefix" and prefix_len is not None:
        ...
    tgt_pad_mask_full = torch.zeros((B, MAX_T), dtype=torch.bool, device=device)
    tgt_pad_mask_full[:, :seq_len] = tgt_pad_mask[:, 0, :].bool()
    tgt_pad_mask_full = tgt_pad_mask_full[:, None, :]  # (B, 1, MAX_T)
    attn_mask = future_mask & ~tgt_pad_mask_full  # True = attend, False = pad

    return attn_mask.unsqueeze(1)  # (B, 1, seq_len, MAX_T)
```

`diagonal=0` means the current token **can** attend to itself. The elided
branches restrict the window to exactly `sliding_window` tokens and let
prefix-LM positions attend bidirectionally within the prefix. Separate
builders handle cached prefill (`_chunk_attn_mask`, using absolute positions
against the allocated cache), image-aware masking (`_update_causal_mask`,
letting image tokens attend to each other), and sliding-window hybrids.

### 9.3 The decoder stack and the KV cache

`TransformerDecoder` (`transformer.py`) inherits three mixins —
`ChunkedPrefillMixin`, `KVCacheMixin`, `AttnMaskMixin` — plus `DecoderBase`.
Its public `forward` dispatches to compiled/CUDA-graph paths when enabled; the
ordinary sequence of operations lives in `_forward_eager`
(`transformer.py`):

1. Unpack `enc_out`, `tgt_pad_mask` (required), `src_pad_mask`, alignment flags.
2. Compute absolute positions: `current_step = cache_seqlens[0]` if a cache is
   active, else 0; `pos_ids_1d = current_step + arange(S)`.
3. Select per-layer RoPE tables (global/local for sliding-window hybrids).
4. Build the attention mask (causal / chunked / single-step, depending on mode).
5. Run each `TransformerDecoderLayer` with encoder memory, RoPE, masks, cache state.
6. Apply the final norm, then advance the cache cursor: `cache_seqlens.add_(S)`.
7. Package attentions: `attns["std"]` is the first head of the last layer's
   attention, `(B, Q, K)`.

The **KV cache** (`kv_cache.py`) is allocated per layer at the first decode
call (`_init_cache`, called from the predictor at `step == 0`;
`KVCacheMixin` in `kv_cache.py`, abridged):

```python
if self.dynamic_shapes:
    self.cache_len_tgt = l  # kv cache starts at target length and grows
    ...
else:
    self.cache_len_tgt = self.kvcache_maxsize  # kv cache is set to max and remains static
...
self.cache_seqlens = torch.zeros((b,), device=device, dtype=torch.int32)

for index, layer in enumerate(self.transformer_layers):
    ...
    else:
        attention = layer.self_attn
        heads_kv = attention.heads_kv // attention.parallel_gpu
        shape = (b, self.cache_len_tgt, heads_kv, attention.dim_per_head)
        shapes = {"kcache": shape, "vcache": shape}
    ...
    for name, shape in shapes.items():
        ...
        setattr(attention, name, torch.zeros(shape, dtype=state_dtype, device=device))
    if layer.layer_type != "linear_attention":
        attention.cache_leftpad = cache_leftpad
        if layer.context_attn:
            layer.context_attn._prefill_cache(enc_out)
```

So each full-attention layer owns `kcache`/`vcache` of shape
`(B, cache_len, K, D)`; `cache_seqlens` is the per-row write cursor; linear
attention layers (GatedDeltaNet) store convolutional/recurrent state instead;
and cross-attention layers prefill their K/V from `enc_out` once. `_extend_cache`
grows dynamic caches in blocks of 32; `_disable_cache` releases everything
after a request.

The resulting timeline for generation:

```
Prefill (step 0):   input = prompt/start tokens (length S)
                    positions 0..S-1, K/V written for all S inputs, causal mask
                    cursor += S; only the LAST hidden state goes to the generator
Decode (step n):    input = last selected token (length 1)
                    position = cursor; its K/V written at that slot
                    attend over valid cached positions; cursor += 1
```

A newly selected token's K/V are written on the **next** decoder call, when
that token is fed back as input.

---

## 10. Assembling the model

**Source**

- [`models/model.py::EncoderDecoderModel.forward`](../../eole/models/model.py)
- [`models/model.py::BaseModel.build_generator`](../../eole/models/model.py)

### 10.1 Construction

`BaseModel.build` → `cls.build_blocks` → the `build_*` dispatchers. Encoder and
decoder types are looked up in registries, not hard-coded (`model.py`):

```python
def build_encoder(model_config, running_config=None):
    """
    Various encoder dispatcher function.
    Args:
        opt: the option in current environment.
    """
    enc_type = model_config.encoder.encoder_type
    return str2enc[enc_type](model_config.encoder, running_config=running_config)


def build_decoder(model_config, running_config=None):
    """
    Various decoder dispatcher function.
    Args:
        opt: the option in current environment.
    """
    dec_type = (
        "ifrnn"
        if model_config.decoder.decoder_type == "rnn" and model_config.input_feed
        else model_config.decoder.decoder_type
    )
    return str2dec[dec_type](
        model_config.decoder,
        running_config=running_config,
    )
```

`str2enc` / `str2dec` live in [`eole/encoders/__init__.py`](../../eole/encoders/__init__.py) and
[`eole/decoders/__init__.py`](../../eole/decoders/__init__.py); `get_model_class` (`models/registry.py`) maps a
config to a topology class (`EncoderDecoderModel`, `DecoderModel`,
`EncoderModel`, vision/audio/scoring variants).

### 10.2 The encoder–decoder forward (training)

`EncoderDecoderModel.forward` (`model.py`) is the teacher-forced
training pass:

```python
def forward(self, src, tgt, src_len, with_align=False, **kwargs):
    """An EncoderDecoderModel forward the src side to the encoder.
    Then the output of encoder ``enc_out`` is forwarded to the
    decoder along with the target excluding the last token.
    The decoder state is initiliazed with:
    * enc_final_hs in the case of RNNs
    * enc_out + enc_final_hs in the case of CNNs
    * src in the case of Transformer"""
    src_pad_mask = src.eq(self.src_pad_idx).unsqueeze(1)  # [B, 1, T_src]
    enc_out, enc_final_hs = self.encoder(
        self.src_emb(src),
        pad_mask=src_pad_mask,
    )
    self.decoder.init_state(src=src, enc_out=enc_out, enc_final_hs=enc_final_hs)
    dec_in = tgt[:, :-1]
    tgt_pad_mask = dec_in.eq(self.tgt_pad_idx).unsqueeze(1)  # [B, 1, T_tgt]

    dec_out, attns = self.decoder(
        self.tgt_emb(dec_in),
        enc_out=enc_out,
        with_align=with_align,
        src_pad_mask=src_pad_mask,
        tgt_pad_mask=tgt_pad_mask,
    )
    ...
    return ModelOutput(dec_out=dec_out, attns=attns, estim=estim)
```

The crucial line is `dec_in = tgt[:, :-1]`: the decoder sees the target
**shifted right by one**, and the loss (Chapter 11) compares against
`tgt[:, 1:]`. This class sets `tgt_shift = 1`. `DecoderModel` (decoder-only LM)
sets `tgt_shift = 0` and embeds the full `src` as input — the shift is instead
baked into the data pipeline (Chapter 3's `full[:-1]` / `full[1:]` pair).
The elided tail is the optional estimator head (average- or last-token pooling
plus a small `FeedForward`).

Note what this forward does **not** do: it returns hidden states
`(B, T, C)`, not vocabulary logits. The generator is applied later — by
`LossCompute` during training, by `_decode_and_generate` during inference.

### 10.3 ModelOutput and the generator

```python
# eole/models/model.py (abridged)
@dataclass
class ModelOutput:
    """Structured output from model forward pass.

    Replaces the raw tuple ``(dec_out, attns, estim)`` with a named
    dataclass while remaining backward-compatible via tuple unpacking.

    ..."""

    dec_out: torch.Tensor
    attns: Optional[Union[Dict[str, Any], torch.Tensor, tuple]] = None
    estim: Optional[torch.Tensor] = None
    mtp_outputs: Optional[list] = None

    def __iter__(self):
        """Allow tuple unpacking: ``dec_out, attns, estim = model(...)``."""
        return iter((self.dec_out, self.attns, self.estim))
```

`build_generator` (`model.py`) creates the vocabulary projection
`nn.Linear(hidden_size, len(vocabs["tgt"]))`; with
`share_decoder_embeddings` its weight is tied to the target embedding table
(`self.generator.weight = self.tgt_emb.embeddings.weight`). This is distinct
from `share_embeddings`, which ties the source and target **word embedding**
tables in encoder–decoder models.

---

## 11. The training step

**Source**

- [`training/launcher.py::train`](../../eole/training/launcher.py)
- [`training/worker.py::train_worker`](../../eole/training/worker.py)
- [`training/trainer.py::Trainer._accum_batches`](../../eole/training/trainer.py)
- [`training/trainer.py::GradientSynchronizer.synchronize`](../../eole/training/trainer.py)
- [`training/loss.py::LossCompute.forward`](../../eole/training/loss.py)
- [`training/optimizers.py::Optimizer.step`](../../eole/training/optimizers.py)

### 11.1 From CLI to loop

`launcher.train(config)` validates the config, then either calls
`train_worker` directly (single process) or spawns one process per rank
(`training/parallel.py`). `train_worker` (`worker.py`) builds, in
order: vocabularies and transforms, the model (`model_class.for_training`),
the `Optimizer`, the model saver, the `Trainer`, and the train/validation
iterators — then calls `Trainer.train()` (`trainer.py`).

### 11.2 Gradient accumulation and normalization

`Trainer.train()` iterates over `(batches, normalization)` groups produced by
`_accum_batches` (`trainer.py`):

```python
def _accum_batches(self, iterator):
    """Accumulate batches for gradient accumulation."""
    batches = []
    normalization = 0
    accum_count = int(self.accum_count_scheduler.current_value)

    for batch, bucket_idx in iterator:
        batches.append(batch)

        if self.batch_objective is not None:
            normalization += self.batch_objective.batch_size(batch)
        elif self.config.normalization == "tokens":
            num_tokens = batch["tgt"][:, 1:].ne(self.train_loss.padding_idx).sum()
            normalization += num_tokens.item()
            normalization -= len(batch["tgt"])
        else:
            normalization += len(batch["tgt"])

        if len(batches) == accum_count:
            yield batches, normalization
            ...
            batches = []
            normalization = 0

    if batches:
        yield batches, normalization
```

One **optimizer step per group**. The default `normalization="sents"` counts
sentences; `"tokens"` uses the exact expression above (non-padding target
tokens in `tgt[:, 1:]`, minus the batch size). Each microbatch's summed loss is
divided by the **same group-wide** normalization, and autograd accumulates
gradients across microbatches until the single `optim.step()`:

```python
# eole/training/trainer.py (_process_accumulated_batches, abridged)
self.optim.zero_grad(set_to_none=True)

accum_count = int(self.accum_count_scheduler.current_value)

oom_occurred = False

for k, batch in enumerate(batches):
    success = self.batch_processor.process_batch(batch, normalization, accum_count, total_stats, report_stats)
    if not success:
        oom_occurred = True

# In multi-GPU data parallel, synchronize OOM status across ranks
...
# CRITICAL: Always synchronize and step if no OOM
self.gradient_synchronizer.synchronize()
self.optim.step()
```

The microbatch itself (`BatchProcessor.process_batch` → `_compute_loss`,
`trainer.py`): under autocast, run `model(src, tgt, src_len)`, unpack
`ModelOutput`, call `self.train_loss(batch, model_out, attns, ...)`, divide by
`normalization`, and `self.optim.backward(loss)`. CUDA OOM on a microbatch is
caught, the batch skipped, and — in data-parallel mode — all ranks vote via
`all_reduce(MAX)` to skip the update together (the elided block above).

### 11.3 The loss

`LossCompute` (`training/loss.py`) wraps the generator and the criterion. The
criterion is plain PyTorch (`loss.py`):

```python
tgt_shift_idx = model.tgt_shift

if config.model.generator_function == "sparsemax":
    criterion = SparsemaxLoss(ignore_index=padding_idx, reduction="sum")
else:
    criterion = nn.CrossEntropyLoss(
        ignore_index=padding_idx,
        reduction="sum",
        label_smoothing=config.training.label_smoothing,
    )
```

Label smoothing is delegated to `nn.CrossEntropyLoss`; reduction is **`sum`**
(not mean), which is why the trainer divides by the normalization count
itself. `LossCompute.forward` (`loss.py`, abridged) builds the
flattened, shifted target and adds auxiliary terms:

```python
def forward(self, batch, output, attns, estim=None, mtp_outputs=None):
    """Compute the forward loss, composed of CE + auxiliary losses."""
    ...
    # take into account here the tgt_shift_index (0 / 1 = LM/NMT)
    flat_tgt = batch["tgt"][:, self.tgt_shift_index :].contiguous().view(-1)

    # Core cross-entropy loss
    loss, scores = self._compute_ce_loss(output, flat_tgt)

    # Auxiliary losses
    loss = self._compute_align_loss(batch, attns, loss)

    if self.lambda_coverage != 0.0:
        coverage_loss = self._compute_coverage_loss(attns["std"], attns["coverage"], flat_tgt)
        loss += coverage_loss

    loss = self._compute_lm_prior_loss(output, batch, loss)
    ...
    estimloss = self._compute_estim_loss(estim, batch, loss.device)
    ...
    return loss, stats, estimloss
```

The elided regions add the MTP auxiliary loss, compute attention entropy for
logging, and accumulate statistics. `_compute_ce_loss` (`loss.py`)
applies the generator to the flattened (`_bottle`d) decoder output and
evaluates the criterion in float32:

```python
def _compute_ce_loss(self, output, flat_tgt):
    """Compute cross-entropy (or sparsemax) loss and return (loss, scores)."""
    ...
    if self.generator is not None:
        scores = self.generator(self._bottle(output))
        if isinstance(self.criterion, SparsemaxLoss):
            scores = LogSparsemax(scores.to(torch.float32), dim=-1)
        loss = self.criterion(scores.to(torch.float32), flat_tgt)
    else:
        loss = torch.tensor([0.0], device=output.device)
        scores = None
    return loss, scores
```

### 11.4 The optimizer and the Noam schedule

`Optimizer` (`training/optimizers.py`) wraps a PyTorch optimizer with learning-rate
scheduling, gradient clipping and AMP. The schedule from the paper is
`noam_decay` (`optimizers.py`):

```python
def noam_decay(step: int, warmup_steps: int, model_size: int) -> float:
    """Learning rate schedule from 'Attention Is All You Need'.

    https://arxiv.org/pdf/1706.03762.pdf
    """
    return model_size ** (-0.5) * min(step ** (-0.5), step * warmup_steps ** (-1.5))
```

`Optimizer.learning_rate()` multiplies this scale by the configured base LR.
With base rate η, model size d, warmup w and step t:

```
LR(t) = η · d^(-1/2) · min(t^(-1/2), t · w^(-3/2))
      = η · d^(-1/2) · t · w^(-3/2)     (linear warmup,  t < w)
        η · d^(-1/2) · t^(-1/2)         (inverse-sqrt decay, t ≥ w)
```

Other schedules (`cosine`, `rsqrt`, `noamwd`, exponential) are selected in
`make_learning_rate_decay_fn`. The update itself (`Optimizer.step`,
`optimizers.py`), in exact order:

```python
def step(self) -> None:
    """Update model parameters based on gradients.

    Handles learning rate updates, gradient clipping, and AMP scaling.
    """
    learning_rate = self.learning_rate()

    # Unscale gradients if using AMP
    if self._scaler is not None:
        self._scaler.unscale_(self._optimizer)

    # Update learning rate and apply gradient clipping
    for group in self._optimizer.param_groups:
        group["lr"] = learning_rate
        if self._max_grad_norm > 0:
            clip_grad_norm_(group["params"], self._max_grad_norm)

    # Perform optimizer step with optional AMP scaling
    if self._scaler is not None:
        self._scaler.step(self._optimizer)
        self._scaler.update()
    else:
        self._optimizer.step()

    self._decay_step += 1
    self._training_step += 1
```

### 11.5 Distributed synchronization

`GradientSynchronizer.synchronize()` in `training/trainer.py` runs after
all microbatches have backpropagated and before the optimizer step.
In data-parallel training, two ranks can route tokens to different experts.
If each rank reduced only its local gradients, the ranks could disagree
about which tensors to exchange.

1. Each rank lists trainable parameters in model order and marks each
   gradient as missing, dense or unsupported.
2. An all-reduce with `MAX` finds the union of active parameters and lets
   every rank reject unsupported layouts before reducing gradients.
3. For an active parameter with no local gradient, the rank contributes
   zeros. Parameters unused everywhere keep `grad=None`, so the optimizer
   skips them, including momentum and weight decay.
4. `all_reduce_and_rescale_tensors` averages the selected gradients across
   data-parallel ranks.

Because each rank normalized its loss by the **mean** per-rank token/sentence
count (computed with an all-reduce before the step), averaging the gradients
yields exactly the global summed loss normalized once by the global count.
Tensor-parallel mode instead sums only the replicated LoRA gradients
(`lora_A`/`lora_B` of specific layer types). Validation, early stopping
(broadcast from rank 0) and checkpointing (rank 0 writes, then a barrier) round
out the loop; checkpoints are written as `<model_path>/step_N/` containing
`model.00.safetensors`, `optimizer.pt`, `vocab.json` and `config.json`.

---

## 12. Inference: from prompt to tokens

**Source**

- [`predict/engine.py::InferenceEnginePY`](../../eole/predict/engine.py)
- [`predict/inference.py::Inference._decode_and_generate`](../../eole/predict/inference.py)
- [`predict/translator.py::Translator._decode_loop`](../../eole/predict/translator.py)
- [`predict/generator.py::GeneratorLM`](../../eole/predict/generator.py)
- [`predict/decode_strategy.py::build_decode_strategy`](../../eole/predict/decode_strategy.py)
- [`predict/beam_search.py::BeamSearchBase.advance`](../../eole/predict/beam_search.py)
- [`predict/greedy_search.py::GreedySearch`](../../eole/predict/greedy_search.py)

### 12.1 Choosing a predictor

`InferenceEnginePY` builds a predictor with `build_predictor`, which selects
the class from the model structure (`predict/__init__.py`, abridged):

```python
def get_infer_class(model_config):
    ...
    if model_config.decoder is None:
        return Encoder
    elif model_config.encoder is None:
        return GeneratorLM
    elif model_config.encoder.encoder_type == "vision":
        return GeneratorLM
    elif getattr(model_config.encoder, "data_type", "text") == "audio":
        return AUDIO_PREDICTORS.get(architecture, AudioPredictor)
    else:
        return Translator
```

`Translator` handles encoder–decoder models; `GeneratorLM` handles
decoder-only (and vision-language) generation. Both share the decoding
machinery in `Inference` (`predict/inference.py`): special-token IDs, the
batched decode loop, `_decode_and_generate`, and result reporting.

### 12.2 One decode step: `_decode_and_generate`

The shared workhorse (`inference.py`, abridged):

```python
def _decode_and_generate(self, decoder_in, enc_out, src_len, step=None, ...):
    ...
    src_pad_mask = self._source_padding_mask(enc_out, src_len)
    ...
    else:
        emb = self.model.tgt_emb(decoder_in, step=step)
    ...
    tgt_pad_mask = decoder_in.eq(self._tgt_pad_idx).unsqueeze(1)  # [B, 1, T_tgt]
    if step is not None and step > 0:
        # Generated tokens are real cache inputs, even if their ID equals
        # PAD. Sequential decode already consumes them; a multi-token
        # verifier must not turn those same inputs into GDN no-ops.
        tgt_pad_mask = torch.zeros_like(tgt_pad_mask)
    ...
    if step == 0:
        self.model.decoder._init_cache(emb, tgt_pad_mask, enc_out=enc_out)
    ...
    dec_out, dec_attn = self.model.decoder(
        emb,
        enc_out=enc_out,
        step=step,
        return_attn=self.global_scorer.has_cov_pen or return_attn,
        src_pad_mask=src_pad_mask,
        tgt_pad_mask=tgt_pad_mask,
        ...
    )
    ...
    if step == 0 and dec_out.dim() == 3 and dec_out.size(1) > 1:
        dec_out = dec_out[:, -1:, :]
    ...
    scores = self.model.generator(dec_out.squeeze(1))
    log_probs = log_softmax(scores, dim=-1)  # we keep float16 if FP16
    ...
    return log_probs, attn
```

Three things to notice:

1. **Step 0 initializes the KV cache** (`_init_cache`) — this is the prefill.
   For `GeneratorLM` the input at step 0 is the *whole prompt*; for
   `Translator` it is the single decoder-start token (the encoder has already
   run once, outside the loop).
2. **A multi-token prefill keeps all hidden states for the cache but sends
   only the last position to the generator** (`dec_out[:, -1:, :]`).
3. **Generated tokens are never masked as padding**, even if their ID happens
   to equal the PAD id — they are real cache inputs.

### 12.3 The `Translator` loop (encoder–decoder)

The encoder runs once per batch; then `_decode_loop`
(`translator.py`) iterates until the search strategy stops:

```python
def _decode_loop(self, decode_strategy, enc_out, parallel_paths):
    """Run decode steps until the strategy asks to stop."""
    for step in range(decode_strategy.max_length):
        decoder_input = decode_strategy.current_predictions.view(-1, 1)
        log_probs, attn = self._decode_and_generate(
            decoder_input,
            enc_out,
            src_len=decode_strategy.src_len,
            step=step,
            return_attn=decode_strategy.return_attention,
        )
        decode_strategy.advance(log_probs, attn)
        any_finished = any([any(sublist) for sublist in decode_strategy.is_finished_list])
        if any_finished:
            decode_strategy.update_finished()
            if decode_strategy.done:
                break

        select_indices = decode_strategy.select_indices

        if any_finished and not decode_strategy.static_batch_size:
            # Reorder states.
            enc_out = self._reorder_encoder_out(enc_out, select_indices)

        if parallel_paths > 1 or (any_finished and not decode_strategy.static_batch_size):
            self.model.decoder.map_state(lambda state: state[select_indices])

        self.model.decoder._extend_cache()  # noop when dynamic_shapes is False
```

Each iteration: feed the last selected token → get log-probs → let the strategy
pick the next tokens → reorder encoder output and **all decoder caches** by the
chosen parent indices (`map_state`) → grow the cache if needed. The encoder is
never re-run inside the loop, and cross-attention K/V stay cached.

`GeneratorLM` differs in one key respect (`generator.py`): at step 0 it
passes the **entire prompt** as `decoder_input`, then tiles the resulting
log-probs and decoder state across beams *after* the single prompt pass — the
prompt is computed once at batch size `B`, not once per beam:

```python
decoder_input = state.src if state.step == 0 else decode_strategy.current_predictions.view(-1, 1)
cur_position = state.step if state.step == 0 else state.step + state.prefill_length - 1
```

### 12.4 Beam search

`build_decode_strategy` (`decode_strategy.py`) picks `BeamSearch` /
`BeamSearchLM` by default, and `GreedySearch` / `GreedySearchLM` when sampling
parameters (`top_k`, `top_p`, penalties) are set. The beam search core is
`BeamSearchBase.advance` (inherited by `BeamSearch`, abridged):

```python
def advance(self, log_probs, attn):
    vocab_size = log_probs.size(-1)
    ...
    _B = log_probs.shape[0] // self.beam_size
    ...
    # force the output to be longer than self.min_length
    step = len(self)
    self.ensure_min_length(log_probs)
    self.ensure_unk_removed(log_probs)
    ...
    # Multiply probs by the beam probability.
    cumulative = log_probs + self.topk_log_probs.view(_B * self.beam_size, 1)

    # if the sequence ends now, then the penalty is the current
    # length + 1, to include the EOS token
    length_penalty = self.global_scorer.length_penalty(step + 1, alpha=self.global_scorer.alpha)
    if length_penalty != 1:
        curr_scores = cumulative / length_penalty
    else:
        curr_scores = cumulative

    # Avoid any direction that would repeat unwanted ngrams
    self.block_ngram_repeats(curr_scores)

    # Pick up candidate token by curr_scores
    self.topk_scores, self.topk_ids = self._pick(curr_scores)

    # Recover log probs.
    # Length penalty is just a scalar. It doesn't matter if it's applied
    # before or after the topk.
    self.topk_log_probs = self.topk_scores * length_penalty

    # Resolve beam origin and map to batch index flat representation.
    self._batch_index = self.topk_ids // vocab_size + self._beam_offset[:_B].unsqueeze(1)
    self.select_indices = self._batch_index.view(_B * self.beam_size)
    self.topk_ids %= vocab_size

    # Append last prediction to reordered alive sequence
    self.alive_seq = torch.cat(
        [
            self.alive_seq[self.select_indices],
            self.topk_ids.view(_B * self.beam_size, 1),
        ],
        -1,
    )
    ...
```

Reading it closely:

- **Candidates** are all `(parent beam, token)` pairs: `log_probs` `(B·K, V)`
  plus each beam's cumulative score, flattened to `(B, K·V)` in `_pick`, which
  takes `torch.topk(..., beam_size)`.
- **Parent recovery** is integer arithmetic: `topk_ids // vocab_size` is the
  parent beam, `topk_ids % vocab_size` the token. `select_indices` gathers the
  parent's `alive_seq` — and, back in `_decode_loop`, reorders `enc_out` and
  every KV cache the same way.
- **Length normalization** divides by `length_penalty(step + 1)` — `"avg"`
  means `cur_len ** alpha`, `"wu"` the GNMT-style `((5 + cur_len) / 6) ** alpha`
  (`predict/penalties.py`). Since the penalty is a scalar per step, dividing
  before or after `topk` does not change the ranking; the code multiplies back
  to recover unnormalized cumulative scores for the next step.
- **EOS** stays in the sequence and the score; finished hypotheses are stored
  by `update_finished`, finished beams are masked to `-65504` so they cannot
  reactivate, and decoding stops when enough hypotheses are collected (or
  `max_length` is hit, which finishes all paths).
- Initial beam scores are `[0, -inf, -inf, ...]` per batch element, so only
  beam 0 is active at step 0 — the `K` initial paths do not compete as if they
  were independent hypotheses.

`GreedySearch` shares the same loop but picks one token per path
(`sample_with_temperature` handles argmax, temperature, top-p then top-k
filtering, and categorical sampling; filtered logits are set to `-10000`).

### 12.5 From hypotheses to text

After the loop, the request cache is released (`_disable_cache`), and
`report_results` → `PredictionBuilder` converts ID sequences to tokens:
`PredictionBuilder._build_target_tokens` (`predict/prediction.py`)
removes one terminal EOS, maps IDs to tokens through the vocabulary, and the
transform pipe is applied **in reverse** (`TransformPipe.apply_reverse`) to
detokenize. `infer_list` returns nested `(scores, estims, predictions)`;
`infer_file` flattens and writes them.

---

## 13. What we skipped

One thread — a plain Transformer encoder–decoder — cannot show everything.
Here is the map for the roads not taken:

| Topic | Start here |
|---|---|
| Decoder-only LMs, chat templates, prompt/response shifting | `models/model.py::DecoderModel`, `inputters/text_utils.py::Numericalizer`, `predict/generator.py` |
| Mixture-of-Experts | `eole/modules/moe/` (`EXPERT_EXECUTORS` registry) |
| Linear attention / hybrid models (Gated DeltaNet) | `eole/modules/gdn/`, `layer_type="linear_attention"` in `decoders/transformer_layer.py` |
| Quantization (AWQ, AutoRound, GGUF, FP8 KV) | `eole/modules/quant/` (`QUANT_BACKENDS`), [`eole/modules/attention/fp8_kv.py`](../../eole/modules/attention/fp8_kv.py), `csrc/quantization/` |
| LoRA / fine-tuning | [`eole/modules/mlp/lora.py`](../../eole/modules/mlp/lora.py), `BaseModel.maybe_lora` |
| Vision / OCR models | [`eole/encoders/vision.py`](../../eole/encoders/vision.py), `eole/adapters/`, `VisionEncoderDecoderModel` |
| Speech (Whisper, Conformer) | [`eole/encoders/audio.py`](../../eole/encoders/audio.py), `conformer.py`, `predict/audio_predictor.py` |
| Scoring / quality estimation (COMET, MetricX) | `eole/scorers/`, `EncoderDecoderScoringModel`, `predict/*scorer*.py` |
| Continuous batching & serving | [`eole/predict/continuous_service.py`](../../eole/predict/continuous_service.py), `eole/server/` |
| Speculative decoding (MTP, draft/verify) | `eole/modules/speculation/`, `predict/generator.py`, `predict/speculative_sampling.py` |
| CUDA graphs / `torch.compile` decode | [`eole/utils/decoder_graph.py`](../../eole/utils/decoder_graph.py), `TransformerDecoder._replay_*` |
| Chunked prefill & prefix caching | [`eole/decoders/chunked_prefill.py`](../../eole/decoders/chunked_prefill.py), [`eole/modules/attention/prefill_cache.py`](../../eole/modules/attention/prefill_cache.py) |
| Fused kernels | `eole/ops/` (Python facade), `eole/triton/`, `csrc/` (RMSNorm, rotary, Marlin GEMM) |
| Checkpoint conversion (HF, GGUF, CTranslate2) | `eole/models/hf_*.py`, `eole/bin/convert/` |
| Alternative legacy models (RNN, CNN) | [`eole/encoders/rnn_encoder.py`](../../eole/encoders/rnn_encoder.py), [`eole/decoders/rnn_decoder.py`](../../eole/decoders/rnn_decoder.py), `eole/modules/legacy/` |

---

## 14. Further reading

- [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) — package map, layering rules,
  registries, and the two end-to-end traces in full detail.
- [`eole/modules/README.md`](../../eole/modules/README.md) — the building-block
  layer and the `modules/` vs `utils/` boundary.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) —
  the document that inspired this one; read it for the from-scratch
  re-implementation and the math derivations.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — the paper.
- [`recipes/`](../../recipes/README.md) — task-oriented, end-to-end examples
  (training, fine-tuning, translation, scoring, serving).
- [`docs/source/Config/config.md`](../source/Config/config.md) — config
  precedence and the meaning of each field referenced in this document.
