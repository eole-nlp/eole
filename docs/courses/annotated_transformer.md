---
sidebar_position: 1
description: Build the 2017 Transformer from scratch in runnable PyTorch — attention, embeddings, positional encoding, stacks, training machinery — with each concept mapped to the Eole codebase.
---

# The Annotated Transformer, with Eole

> Sasha Rush wrote the original [The Annotated Transformer](https://nlp.seas.harvard.edu/2018/04/03/attention.html)
> at Harvard NLP. This course follows his approach and the
> [2022 edition](https://nlp.seas.harvard.edu/annotated-transformer/).
> We rebuild the Transformer from *Attention Is All You Need* (Vaswani et al., 2017)
> in PyTorch, train it to copy short sequences and visualize its attention.
>
> Each **In Eole** box connects a building block to its implementation
> in the library. Follow the file link and search for the named symbol.
> Continue with [The Annotated Eole](annotated_eole.md) for a tour of the
> training and inference code.

## 0. How to read this document

- Run the unquoted Python blocks in order with PyTorch and Matplotlib on CPU.
  Skip the “In Eole” excerpts. The program writes six plots to `figures/`.
  From a checkout, run `python docs/check_courses.py` to execute
  the same blocks in a temporary directory.
- The examples use fixed seeds. Losses, attention patterns and runtime can
  vary with PyTorch version, hardware and thread count.
- Math is written in LaTeX (`$...$`, `$$...$$`): rendered on GitHub and on the
  Eole docs site.
- Notation: $B$ = batch size, $S$/$T$ = source/target length,
  $d_{\text{model}}$ = model dimension (Eole's `hidden_size`), $h$ = heads,
  $d_k = d_{\text{model}}/h$, $V$ = vocabulary size.
- **"In Eole" boxes** show abridged, annotated excerpts. Look up the named
  class or function in the indicated file for the full implementation.

Setup cell — run first:

```python
import copy
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(42)
os.makedirs("figures", exist_ok=True)
```

---

## 1. Background

The Transformer is an encoder–decoder architecture for sequence transduction
(translation, summarization, copying…): the **encoder** reads a source
sequence and builds a contextual representation ("memory"); the **decoder**
generates the target sequence token by token, attending both to what it has
already generated (self-attention) and to the encoder memory (cross-attention).

Everything below is built from one primitive — **attention** — plus
feed-forward layers, embeddings, and residual connections. No recurrence, no
convolutions.

```
                 ┌─────────────────────────────────────────┐
  src tokens ───▶│ Embeddings + positions                  │
                 │  └─ EncoderLayer × N                    │
                 │       self-attention + feed-forward     │
                 │  └─ final norm                          │
                 └──────────────┬──────────────────────────┘
                                │ memory (B, S, d_model)
  tgt tokens ───▶┌──────────────▼──────────────────────────┐
                 │ Embeddings + positions                  │
                 │  └─ DecoderLayer × N                    │
                 │       masked self-attention             │
                 │       cross-attention over memory       │
                 │       feed-forward                      │
                 │  └─ final norm                          │
                 └──────────────┬──────────────────────────┘
                                │
                         Generator (linear → V)
                                │
                         log-probs over vocabulary
```

---

## 2. Attention

### 2.1 Scaled dot-product attention

Attention maps a **query** and a set of **key–value** pairs to an output.
Compatibility between query and key is a dot product; scaling by
$1/\sqrt{d_k}$ keeps the logits' variance stable as $d_k$ grows; a softmax
turns scores into weights; the output is the weighted sum of values:

$$
\mathrm{Attention}(Q, K, V) \;=\; \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V
$$

```python
def attention(query, key, value, mask=None, dropout=None):
    """Scaled dot-product attention. mask: bool, True = allowed to attend."""
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, -1e9)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn
```

The `mask` (bool, `True` = allowed to attend) removes padding positions and,
on the decoder side, future positions. Masked scores are set to $-10^9$ so
their softmax weight is ~0. The function also returns the weights
`p_attn` — we will visualize them in [§12](#12-attention-visualization).

> **In Eole** — [`eole/modules/attention/multi_headed_attn.py`](../../eole/modules/attention/multi_headed_attn.py).
> `MultiHeadedAttention._compute_attention` has **two paths**. The manual path
> is recognizably the function above, with two stability details: the scale is
> applied to Q *before* the matmul, and the softmax runs in float32:
> ```python
> # Scale Q before Q·Kᵀ (to prevent fp16 overflow)
> scores = torch.matmul(
>     query.transpose(1, 2) * scale,
>     key.transpose(1, 2).transpose(2, 3),
> )
> ...
> scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)
> ...
> attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
> ```
> The **fast path** delegates to PyTorch's fused
> `scaled_dot_product_attention` (via the `eole.ops._sdpa` wrapper) whenever
> possible — non-CPU tensors, no attention weights requested. Same math,
> fused kernel. Mask convention is identical: inside attention, `True` means
> *attend*.

### 2.2 Multi-head attention

One attention distribution may not be enough: the paper runs $h$ attention
"heads" in parallel, each on a learned $d_k$-dimensional slice of the input,
then concatenates and projects:

$$
\mathrm{head}_i = \mathrm{Attention}\!\left(QW_i^Q,\; KW_i^K,\; VW_i^V\right)
$$

$$
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\; W^O
$$

```python
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        # one projection each for Q, K, V and the final output
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.attn = None
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)  # same mask for all heads
        nbatches = query.size(0)
        # (B, L, d_model) -> (B, h, L, d_k) for Q, K, V
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)
        # (B, h, L, d_k) -> (B, L, d_model)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)
```

Four projections ($Q$, $K$, $V$, output), one reshape into heads, the attention
of §2.1, and a merge back. `self.attn` stores the last attention weights for
inspection — that is what the figures in §12 read out.

> **In Eole** — `MultiHeadedAttention.__init__`
> (`multi_headed_attn.py`). The four projections are **separate
> attributes**, not a `ModuleList`, and K/V can be narrower than Q:
> ```python
> self.linear_keys = skip_init(
>     nn.Linear,
>     in_features=model_config.hidden_size,
>     out_features=self.dim_per_head * self.heads_kv // self.parallel_gpu,
>     bias=...,
> )
> self.linear_values = skip_init(nn.Linear, ...)   # same width as keys
> self.linear_query = skip_init(
>     nn.Linear,
>     in_features=model_config.hidden_size,
>     out_features=q_out_features,                  # heads * dim_per_head
>     bias=model_config.add_qkvbias,
> )
> ...
> self.final_linear = skip_init(nn.Linear, ...)     # back to hidden_size
> ```
> That `heads_kv` asymmetry is how Eole gets **multi-query and
> grouped-query attention without separate classes**: `heads_kv == heads` is
> ordinary MHA, `heads_kv == 1` is MQA, anything in between is GQA. The head
> split uses helpers `bld_to_blhd` / `blhd_to_bld` that keep tensors in
> `(B, L, H, D)` layout — Eole only transposes to `(B, H, L, D)` inside the
> SDPA wrapper, whereas the toy above transposes up front. Extras you will
> meet in the real class: optional Q/K norms, gated queries, relative-position
> and Alibi biases, a fused QKV projection for inference, and the KV cache
> (§10.2).

---

## 3. Position-wise feed-forward networks

Each sublayer ends with a two-linear feed-forward network applied to every
position independently (same weights across positions), with inner dimension
$d_{\text{ff}} = 4 \times d_{\text{model}}$ in the paper:

$$
\mathrm{FFN}(x) = \max(0,\; xW_1 + b_1)\; W_2 + b_2
$$

```python
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))
```

The inner dimension is where most of the parameters live.

> **In Eole** — [`eole/modules/mlp/transformer_mlp.py::MLP`](../../eole/modules/mlp/transformer_mlp.py). Same skeleton —
> `gate_up_proj` is $W_1$, `down_proj` is $W_2$ — but modern configs use
> **gated activations** (`gated-silu`, `gated-gelu`), which add a third
> projection `up_proj` to implement SwiGLU or GEGLU, respectively:
> ```python
> mlp_out = self.maybe_ckpt(self.gate_up_proj, x)
> mlp_out = self.activation(mlp_out)
> mlp_out.mul_(self.maybe_ckpt(self.up_proj, x))   # ⊙ Up(x)
> ...
> mlp_out = self.maybe_ckpt(self.down_proj, mlp_out)
> ```
> i.e. $\mathrm{FFN}(x) = \mathrm{Down}\!\left(\mathrm{Act}(\mathrm{Gate}(x)) \odot \mathrm{Up}(x)\right)$.
> `maybe_ckpt` wraps the linears in activation checkpointing when configured,
> and `_fuse_gate()` can merge gate/up into one projection at inference time.
> Residuals and norms are *not* in this module — they belong to the layers (§6).

---

## 4. Embeddings and the generator

Token IDs become vectors through a learned embedding table $E$, scaled by
$\sqrt{d_{\text{model}}}$ so embedding magnitudes don't dwarf the positional
signal added next:

$$
\mathrm{Embed}(x) \;=\; \sqrt{d_{\text{model}}}\; \cdot\; E[x]
$$

```python
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super().__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)
```

At the top of the decoder, a linear layer projects hidden states back to
vocabulary size. Here it also applies `log_softmax`, because the training
criterion of §10.4 expects log-probabilities:

```python
class Generator(nn.Module):
    """Projects hidden states to vocabulary log-probabilities."""

    def __init__(self, d_model, vocab):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return F.log_softmax(self.proj(x), dim=-1)
```

> **In Eole** — embeddings: [`eole/modules/mlp/embeddings.py::Embeddings`](../../eole/modules/mlp/embeddings.py)
> (same table + `padding_idx`; the $\sqrt{d_{\text{model}}}$ scaling happens
> inside `PositionalEncoding.forward` for sinusoidal models, or behind a
> `normalize` flag). Generator: [`eole/models/model.py::BaseModel.build_generator`](../../eole/models/model.py)
> builds a plain `nn.Linear(hidden_size, vocab_size)` that
> does **not** apply `log_softmax`; raw logits go to `nn.CrossEntropyLoss`
> during training (which applies log-softmax internally) and to an explicit
> `log_softmax` in `_decode_and_generate` at inference. The paper's embedding
> tying trick is here too:
> ```python
> if model_config.share_decoder_embeddings:
>     self.generator.weight = self.tgt_emb.embeddings.weight
> ```

---

## 5. Positional encoding

Attention is permutation-invariant: shuffle the input tokens and the outputs
shuffle identically. To inject order, the paper adds fixed sinusoids of
different frequencies to the embeddings — dimension pair $(2i, 2i+1)$ is a wave
of wavelength $10000^{2i/d_{\text{model}}}$:

$$
\mathrm{PE}_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),
$$

$$
\mathrm{PE}_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)
```

The table is a **buffer**, not a parameter: computed once, saved with the
model, never trained. Because each dimension is a wave of a different
wavelength, attention can express relative positions as linear
transformations. The cell below plots the table — run it and look at
`figures/positional_encoding.png`:

```python
# --- the positional encoding table, visualized ---
pe = PositionalEncoding(d_model=32, dropout=0.0)
table = pe.pe[0, :100, :].numpy()  # (100 positions, 32 dimensions)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
for dim in range(4, 8):
    ax1.plot(range(100), table[:, dim], label=f"dim {dim}")
ax1.legend()
ax1.set_xlabel("position")
ax1.set_title("Four dimensions of the encoding")
im = ax2.imshow(table.T, aspect="auto", cmap="RdBu")
ax2.set_xlabel("position")
ax2.set_ylabel("dimension")
ax2.set_title("The full encoding table")
fig.colorbar(im, ax=ax2)
fig.tight_layout()
fig.savefig("figures/positional_encoding.png", dpi=150)
plt.close(fig)
```

![Sinusoidal positional encoding: four dimensions as waves, and the full table showing wavelengths growing with dimension](figures/positional_encoding.png)

Low dimensions oscillate quickly, high dimensions slowly — the heatmap's
horizontal bands widen as you go down.

> **In Eole** — [`eole/modules/mlp/embeddings.py::PositionalEncoding`](../../eole/modules/mlp/embeddings.py)
> implements the same sinusoids (two layouts: `SinusoidalInterleaved`, the one
> above, and `SinusoidalConcat`), but stores the buffer as `(max_len, 1, dim)`
> "for back comp" and transposes at use time, scaling by
> $\sqrt{d_{\text{model}}}$ in the same breath:
> ```python
> pe = self.pe.transpose(0, 1)  # (batch x len x dim)
> emb = emb * math.sqrt(self.dim)
> ...
> emb = emb + pe[:, step : emb.size(1) + step, :]
> ```
> **But** most modern Eole models don't add position vectors at all: they use
> **RoPE** (rotary embeddings), which rotates the projected Q and K inside
> attention instead — [`eole/modules/attention/rope.py::RotaryPosition`](../../eole/modules/attention/rope.py) builds
> the `cos_sin` table and `apply_rotary_emb` applies the rotation
> ($q_1\cos - q_2\sin$, $q_1\sin + q_2\cos$ per dimension pair). The embedding
> module's own comment says it: `# Rotary, Alibi, Relative are handled in MHA`.
> Learned absolute positions also remain available
> (`PositionEncodingType.Learned`, with a `past_length` cursor for incremental
> decoding).

---

## 6. Residual connections and layer normalization

Each sublayer (attention, feed-forward) is wrapped in a residual connection
followed by normalization. This document follows the **paper's post-norm**
arrangement — normalize *after* the residual add:

$$
\mathrm{out} \;=\; \mathrm{LayerNorm}\bigl(x + \mathrm{Dropout}(\mathrm{Sublayer}(x))\bigr)
$$

```python
class SublayerConnection(nn.Module):
    """Post-norm residual connection, as in the 2017 paper: norm(x + sublayer(x))."""

    def __init__(self, size, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))
```

> **In Eole** — this is the biggest structural difference from the toy.
> Eole's default (`encoder_layer_style="standard"`) is **pre-norm**: each
> sublayer reads a *normalized* input and the residual wraps the raw branch
> output, $\mathrm{out} = x + \mathrm{Sublayer}(\mathrm{LayerNorm}(x))$.
> From [`eole/encoders/transformer.py::TransformerEncoderLayer.forward`](../../eole/encoders/transformer.py):
> ```python
> if self.postnorm_style:
>     attn_in = layer_in
> else:
>     attn_in = self.input_layernorm(layer_in)      # normalize BEFORE
> self_attn, _ = self.self_attn(attn_in, attn_mask=attn_mask, ...)
> ...
> # apply residual
> self_attn.add_(layer_in)                          # residual on the RAW input
> # prepare feed-forward input
> ff_in = self.post_attention_layernorm(self_attn) if not self.parallel_residual else attn_in
> # add residual after mlp
> update = self.mlp(ff_in)
> return self_attn + update
> ```
> Pre-norm trains more stably at depth, which is why modern stacks prefer it;
> the post-norm branch above is still there (`postnorm`/`roberta` styles), plus
> `parallel_residual` (Phi-style) and `ffn_layernorm` (Gemma-style) layouts.
> The normalization itself is configurable through the `LayerNorm[...]`
> registry in [`eole/constants.py`](../../eole/constants.py): `standard` (`nn.LayerNorm`),
> `standardFP32`, `rms` (`RMSNorm`), `gemma-rms`. Both worlds keep a **final
> norm after the last layer** (see §7).

---

## 7. Encoder and decoder stacks

### 7.1 Encoder

An encoder layer = self-attention + feed-forward, each wrapped in a sublayer
connection. Note the lambda: self-attention takes `(query, key, value)` and
here all three are $x$:

```python
class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = nn.ModuleList([SublayerConnection(size, dropout) for _ in range(2)])
        self.size = size

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)
```

The encoder stacks $N$ of them — `copy.deepcopy` makes each layer's weights
independent — and applies a final norm:

```python
class Encoder(nn.Module):
    """A stack of N layers plus a final norm."""

    def __init__(self, layer, N):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = nn.LayerNorm(layer.size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)
```

### 7.2 Decoder and the causal mask

The decoder layer adds a third sublayer: **cross-attention** over the encoder
memory (`query` from the decoder, `key`/`value` from the memory).
Self-attention must not see the future, so target positions are masked with an
upper triangle — `diagonal=1` excludes the current position from the mask-out,
so a token *can* attend to itself and everything after it is hidden:

```python
def subsequent_mask(size):
    """Mask out subsequent positions. Returns bool, True = allowed to attend."""
    mask = torch.triu(torch.ones(1, size, size, dtype=torch.bool), diagonal=1)
    return ~mask
```

```python
class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = nn.ModuleList([SublayerConnection(size, dropout) for _ in range(3)])

    def forward(self, x, memory, src_mask, tgt_mask):
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)
```

Cross-attention uses `src_mask` only — no causal mask on the encoder memory.
The decoder stack mirrors the encoder:

```python
class Decoder(nn.Module):
    def __init__(self, layer, N):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = nn.LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)
```

> **In Eole** — [`eole/encoders/transformer.py::TransformerEncoder`](../../eole/encoders/transformer.py) and
> [`eole/decoders/transformer.py::TransformerDecoder`](../../eole/decoders/transformer.py) are the same stacks,
> config-driven instead of `deepcopy`-driven. The encoder's forward inverts
> the padding mask once and loops the layers:
> ```python
> pad_mask = pad_mask.unsqueeze(1)
> attn_mask = ~pad_mask                       # True = attend
> for layer in self.transformer_layers:
>     emb = layer(emb, attn_mask, position_embeddings=position_embeddings)
> output = self.layer_norm(emb) if self.layer_norm is not None else emb
> ```
> The decoder layer ([`eole/decoders/transformer_layer.py::TransformerDecoderLayer`](../../eole/decoders/transformer_layer.py))
> chains the same three pre-normed sublayers in `_forward_cross_attn`
> and selects its layout by config
> (`parallel_residual`, `ffn_layernorm`, `layer_types` for hybrid
> linear-attention models). The causal mask lives in
> [`eole/decoders/attn_masks.py::AttnMaskMixin._causal_attn_mask`](../../eole/decoders/attn_masks.py)
> and combines the lower triangle with the padding
> mask, plus options the toy lacks (sliding window, prefix-LM bidirectional
> prefixes, image-aware masking):
> ```python
> future_mask = torch.tril(
>     torch.ones((MAX_T, MAX_T), device=tgt_pad_mask.device, dtype=torch.bool),
>     diagonal=0,
> )
> ...
> attn_mask = future_mask & ~tgt_pad_mask_full  # True = attend, False = pad
> ```
> `TransformerDecoder` also inherits `KVCacheMixin` and
> `ChunkedPrefillMixin` — inference machinery the toy doesn't have (§10.2).

---

## 8. The full model

`EncoderDecoder` wires the stacks together:

```python
class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)
```

`make_model` builds one from shared attention/FFN *templates* deep-copied per
layer, and initializes weights with Xavier uniform, as the paper describes:

```python
def make_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab),
    )
    # Xavier initialization, as described in the paper
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
```

> **In Eole** — [`eole/models/model.py`](../../eole/models/model.py). Construction is **config-driven**:
> `BaseModel.build` → `build_blocks` → `build_encoder` / `build_decoder`,
> which dispatch through the `str2enc` / `str2dec` registries
> ([`eole/encoders/__init__.py`](../../eole/encoders/__init__.py), [`eole/decoders/__init__.py`](../../eole/decoders/__init__.py)) instead of
> hard-coding classes, and `get_model_class` (`models/registry.py`) picks the
> topology (`EncoderDecoderModel`, `DecoderModel`, …) from the config. The
> training forward of `EncoderDecoderModel` (`model.py`) is the toy's
> `forward` with the teacher-forcing shift made explicit:
> ```python
> src_pad_mask = src.eq(self.src_pad_idx).unsqueeze(1)  # [B, 1, T_src]
> enc_out, enc_final_hs = self.encoder(
>     self.src_emb(src),
>     pad_mask=src_pad_mask,
> )
> ...
> dec_in = tgt[:, :-1]
> tgt_pad_mask = dec_in.eq(self.tgt_pad_idx).unsqueeze(1)  # [B, 1, T_tgt]
> dec_out, attns = self.decoder(
>     self.tgt_emb(dec_in),
>     enc_out=enc_out,
>     ...
> )
> return ModelOutput(dec_out=dec_out, attns=attns, estim=estim)
> ```
> Two things to note: the model returns **hidden states**, not logits (the
> generator is applied later, in the loss or in decoding), wrapped in a
> `ModelOutput` dataclass; and the shift $tgt[:, :-1]$ / $tgt[:, 1:]$ is
> tracked by `tgt_shift = 1` — decoder-only models use `tgt_shift = 0`
> because the shift is baked into the data pipeline instead.

---

## 9. A first forward pass

Running the cells so far (small model: $N{=}2$, $d_{\text{model}}{=}128$,
$d_{\text{ff}}{=}256$, $h{=}4$, vocabulary 11):

```python
# --- a first forward pass ---
model = make_model(src_vocab=11, tgt_vocab=11, N=2, d_model=128, d_ff=256, h=4)
src = torch.randint(1, 11, size=(2, 7))
tgt = torch.randint(1, 11, size=(2, 6))
src_mask = (src != 0).unsqueeze(-2)
tgt_mask = (tgt != 0).unsqueeze(-2) & subsequent_mask(tgt.size(1))
print("src           ", tuple(src.shape))
print("src embed     ", tuple(model.src_embed(src).shape))
memory = model.encode(src, src_mask)
print("memory        ", tuple(memory.shape))
print("tgt embed     ", tuple(model.tgt_embed(tgt).shape))
out = model.decode(memory, src_mask, tgt, tgt_mask)
print("decoder out   ", tuple(out.shape))
print("log-probs     ", tuple(model.generator(out).shape))
print(f"parameters    {sum(p.numel() for p in model.parameters()):,}")
```

Actual output:

```
src            (2, 7)
src embed      (2, 7, 128)
memory         (2, 7, 128)
tgt embed      (2, 6, 128)
decoder out    (2, 6, 128)
log-probs      (2, 6, 11)
parameters    667,275
```

The shape flow is the whole architecture in one table: IDs $(B, S)$ →
embeddings $(B, S, d_{\text{model}})$ → memory $(B, S, d_{\text{model}})$ →
decoder output $(B, T, d_{\text{model}})$ → log-probs $(B, T, V)$.
~667k parameters for this toy; the paper's base model has ~65M.

---

## 10. Training machinery

### 10.1 Batches and masks

A `Batch` holds the source, the shifted target pair, and builds the masks.
`self.tgt` / `self.tgt_y` is the teacher-forcing shift: the decoder reads the
target shifted right by one and is scored on the next token. `ntokens` counts
real (non-pad) target tokens — the normalizer for the loss:

```python
# --- batches and masks ---
class Batch:
    """Holds a src/tgt pair and builds the masks the model expects."""

    def __init__(self, src, tgt=None, pad=0):
        self.src = src
        self.src_mask = (src != pad).unsqueeze(-2)  # (B, 1, S), True = real token
        if tgt is not None:
            self.tgt = tgt[:, :-1]   # decoder input:  everything but the last token
            self.tgt_y = tgt[:, 1:]  # loss target:    everything but the first token
            self.tgt_mask = self.make_std_mask(self.tgt, pad)
            self.ntokens = int((self.tgt_y != pad).sum())

    @staticmethod
    def make_std_mask(tgt, pad):
        """Padding mask AND causal mask."""
        tgt_mask = (tgt != pad).unsqueeze(-2)
        return tgt_mask & subsequent_mask(tgt.size(-1))
```

> **In Eole** — `eole/inputters/`. Nothing here is a hand-rolled `Batch`
> class: `DynamicDatasetIter` (`inputters/dynamic_iterator.py`) reads corpora,
> runs the configured `TransformPipe` (tokenization, filtering, noising),
> numericalizes tokens to IDs with architecture-aware special tokens
> (`Numericalizer`, `inputters/text_utils.py` — this is where the
> decoder-only `full[:-1]` / `full[1:]` shift is baked in), sorts by length,
> and cuts **dynamic batches** (`batch_type="tokens"` budgets
> $n_{\text{sents}} \times \text{max\_len}$, not actual token counts).
> `tensorify` (`text_utils.py`) pads with `pad_sequence` — right
> padding for training, optional left padding for decoder-only generation.
> Masks are built later, inside the model and the decoder's `AttnMaskMixin`,
> not in the iterator.

### 10.2 Greedy decoding

At inference there is no target: start from the start symbol, feed the
generated sequence back in, and take the argmax of the last position until
`max_len`. The encoder runs **once**; the decoder re-runs on the whole
generated prefix at every step — simple, but $O(n^2)$ recomputation per token:

```python
# --- greedy decoding ---
def greedy_decode(model, src, src_mask, max_len, start_symbol):
    memory = model.encode(src, src_mask)
    ys = torch.full((1, 1), start_symbol, dtype=torch.long)
    for _ in range(max_len - 1):
        out = model.decode(memory, src_mask, ys, subsequent_mask(ys.size(1)))
        prob = model.generator(out[:, -1])  # only the last position matters
        next_word = prob.argmax(dim=1)
        ys = torch.cat([ys, next_word.view(1, 1)], dim=1)
    return ys
```

> **In Eole** — `eole/predict/`. Same loop structure, but the decoder keeps a
> **KV cache** so each step processes only the newest token.
> `Translator._decode_loop` (`predict/translator.py`):
> ```python
> for step in range(decode_strategy.max_length):
>     decoder_input = decode_strategy.current_predictions.view(-1, 1)
>     log_probs, attn = self._decode_and_generate(
>         decoder_input, enc_out, src_len=..., step=step, ...
>     )
>     decode_strategy.advance(log_probs, attn)
>     ...
>     self.model.decoder.map_state(lambda state: state[select_indices])
> ```
> and `_decode_and_generate` (`predict/inference.py`) initializes
> the cache at step 0 and keeps only the last hidden state for the generator:
> ```python
> if step == 0:
>     self.model.decoder._init_cache(emb, tgt_pad_mask, enc_out=enc_out)
> ...
> if step == 0 and dec_out.dim() == 3 and dec_out.size(1) > 1:
>     dec_out = dec_out[:, -1:, :]
> ...
> scores = self.model.generator(dec_out.squeeze(1))
> log_probs = log_softmax(scores, dim=-1)
> ```
> Per layer, new K/V are appended at the `cache_seqlens` cursor
> (`SelfMHA._update_cache_w_inputs`, `multi_headed_attn.py`);
> cross-attention K/V are projected from the encoder output **once**
> (`ContextMHA._prefill_cache`). `map_state` reorders all caches when beam
> search picks different parents. Search itself is pluggable:
> `GreedySearch` (argmax or temperature/top-k/top-p sampling) and
> `BeamSearch` (`predict/beam_search.py`), selected by
> `build_decode_strategy`.

### 10.3 The Noam learning-rate schedule

The paper warms the learning rate up linearly for $w$ steps, then decays it
proportionally to $1/\sqrt{t}$:

$$
\mathrm{lr}(t) \;=\; \mathrm{factor} \cdot d_{\text{model}}^{-1/2} \cdot \min\!\left(t^{-1/2},\; t \cdot w^{-3/2}\right)
$$

```python
# --- the Noam learning-rate schedule ---
class NoamOpt:
    """Optimizer wrapper implementing the schedule from the paper."""

    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0.0

    def step(self):
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p["lr"] = rate
        self._rate = rate
        self.optimizer.step()

    def rate(self, step=None):
        if step is None:
            step = self._step
        return self.factor * self.model_size ** (-0.5) * min(
            step ** (-0.5), step * self.warmup ** (-1.5)
        )

    def zero_grad(self):
        self.optimizer.zero_grad()
```

> **In Eole** — [`eole/training/optimizers.py::noam_decay`](../../eole/training/optimizers.py)
> uses **the same formula**, with the configured base
> learning rate in the role of `factor`:
> ```python
> def noam_decay(step: int, warmup_steps: int, model_size: int) -> float:
>     """Learning rate schedule from 'Attention Is All You Need'."""
>     return model_size ** (-0.5) * min(step ** (-0.5), step * warmup_steps ** (-1.5))
> ```
> `Optimizer.learning_rate()` multiplies the scale by the base LR, and
> `Optimizer.step()` (`optimizers.py`) sets the rate on each param
> group, unscales AMP gradients, clips by `max_grad_norm`, and only then
> steps. Other schedules (`cosine`, `rsqrt`, `noamwd`, exponential) are
> selected by `decay_method` in the config.

### 10.4 Label smoothing

Instead of a one-hot target, distribute a little probability mass over the
whole vocabulary: confidence $1 - \varepsilon$ on the true token,
$\varepsilon / (V - 2)$ on every other non-pad token. This regularizes the
model. The criterion is KL divergence between the model's log-probabilities
and this smoothed distribution:

$$
y_k \;=\; (1-\varepsilon)\,\mathbb{1}[k = \text{true}] \;+\; \frac{\varepsilon}{V-2}\,\mathbb{1}[k \neq \text{true},\; k \neq \text{pad}]
$$

```python
# --- label smoothing ---
class LabelSmoothing(nn.Module):
    """Distributes (1 - smoothing) on the true token and the rest on the others."""

    def __init__(self, size, padding_idx, smoothing=0.0):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist = None

    def forward(self, x, target):
        # x: log-probs (N, V); target: (N,)
        true_dist = x.detach().clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        true_dist[target == self.padding_idx] = 0.0
        self.true_dist = true_dist
        return self.criterion(x, true_dist)
```

The cell below plots the smoothed distribution for one target
(`figures/label_smoothing.png`):

```python
# --- the smoothed target distribution, visualized ---
torch.manual_seed(0)
crit = LabelSmoothing(size=11, padding_idx=0, smoothing=0.1)
_ = crit(torch.log_softmax(torch.randn(1, 11), dim=-1), torch.tensor([5]))
true_dist = crit.true_dist[0].numpy()
fig, ax = plt.subplots(figsize=(6, 3.5))
colors = ["#999999"] * 11
colors[5] = "#22624f"  # the true token
colors[0] = "#cc3333"  # the padding token, excluded
ax.bar(range(11), true_dist, color=colors)
ax.set_xticks(range(11))
ax.set_xlabel("token id")
ax.set_ylabel("probability")
ax.set_title("Smoothed target distribution (true token = 5, smoothing = 0.1)")
fig.tight_layout()
fig.savefig("figures/label_smoothing.png", dpi=150)
plt.close(fig)
```

![Label smoothing: the smoothed target distribution puts 0.9 on the true token, spreads 0.1 over the other non-pad tokens, and zero on padding](figures/label_smoothing.png)

> **In Eole** — [`eole/training/loss.py::LossCompute.from_config`](../../eole/training/loss.py)
> delegates label smoothing to PyTorch itself, with
> **`reduction="sum"`** (the trainer normalizes externally, like
> `SimpleLossCompute` below does with `norm`):
> ```python
> if config.model.generator_function == "sparsemax":
>     criterion = SparsemaxLoss(ignore_index=padding_idx, reduction="sum")
> else:
>     criterion = nn.CrossEntropyLoss(
>         ignore_index=padding_idx,
>         reduction="sum",
>         label_smoothing=config.training.label_smoothing,
>     )
> ```
> Note the consequence for the generator: `nn.CrossEntropyLoss` expects raw
> logits, which is why Eole's generator does not apply `log_softmax` (§4).
> The two smoothing rules differ. PyTorch mixes the one-hot target with
> a uniform distribution over **all** classes, including the correct class
> and padding. It ignores rows whose target is padding. Our toy spreads
> the extra mass only over incorrect, non-padding classes. Its KL loss and
> Eole’s cross-entropy therefore have different numerical values.

### 10.5 Loss computation

The loss compute applies the generator to the decoder output, flattens
$(B, T, V)$ into $(B{\cdot}T, V)$, and divides the **summed** loss by the
token count so gradients are comparable across batch shapes:

```python
# --- loss computation ---
class SimpleLossCompute:
    def __init__(self, generator, criterion):
        self.generator = generator
        self.criterion = criterion

    def __call__(self, x, y, norm):
        x = self.generator(x)
        raw = self.criterion(
            x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1)
        )
        return raw / norm, raw  # (normalized loss for backward, raw sum for logging)
```

> **In Eole** — [`eole/training/loss.py::LossCompute`](../../eole/training/loss.py). Same division of labor —
> the generator is applied *inside* the loss, the target is flattened with
> the model's shift, and normalization happens outside:
> ```python
> # take into account here the tgt_shift_index (0 / 1 = LM/NMT)
> flat_tgt = batch["tgt"][:, self.tgt_shift_index :].contiguous().view(-1)
> loss, scores = self._compute_ce_loss(output, flat_tgt)
> ```
> `_compute_ce_loss` flattens the decoder output with `_bottle`
> ($(B, T, C) \to (B{\cdot}T, C)$), applies the generator, and evaluates the
> criterion in float32. On top of the cross-entropy, `LossCompute.forward`
> can add guided-alignment, coverage, LM-prior and MTP auxiliary losses, and
> accumulates `Statistics` (loss, token count, accuracy) for reporting.

---

## 11. A tiny copy task

**Task**: the target sequence is identical to the source. The model must
learn to copy — a minimal test that the whole machinery (attention, masking,
shifting, schedule) actually works. Data is random token sequences over a
vocabulary of 11 (0 = pad, 1 = start symbol). `run_epoch` also records
per-step loss and learning rate in `history`, which the next cell plots:

```python
# --- a tiny copy task ---
def data_gen(V, batch_size, seq_len=10):
    """Endless random data for the copy task: target == source."""
    while True:
        data = torch.randint(1, V, size=(batch_size, seq_len))
        data[:, 0] = 1  # start symbol
        yield Batch(data, data.clone(), pad=0)


def run_epoch(data_iter, model, loss_compute, optimizer, steps, report_every=100):
    model.train()
    total_loss, total_tokens = 0.0, 0
    history = {"step": [], "loss": [], "lr": []}
    for step in range(1, steps + 1):
        batch = next(data_iter)
        out = model.forward(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        loss, raw = loss_compute(out, batch.tgt_y, batch.ntokens)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += raw.item()
        total_tokens += batch.ntokens
        history["step"].append(step)
        history["loss"].append(raw.item() / batch.ntokens)
        history["lr"].append(optimizer._rate)
        if step % report_every == 0:
            print(
                f"step {step:4d} | loss/token {total_loss / total_tokens:.4f} "
                f"| lr {optimizer._rate:.2e}"
            )
            total_loss, total_tokens = 0.0, 0
    return history
```

Training run (small model, $\varepsilon = 0.1$, $w = 300$, batch 64, 600
steps — runtime depends on the CPU), then a greedy decode:

```python
torch.manual_seed(42)
V = 11
model = make_model(V, V, N=2, d_model=128, d_ff=256, h=4, dropout=0.1)
criterion = LabelSmoothing(size=V, padding_idx=0, smoothing=0.1)
optimizer = NoamOpt(
    model_size=128, factor=1.0, warmup=300,
    optimizer=torch.optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9),
)
loss_compute = SimpleLossCompute(model.generator, criterion)

print("=== training on the copy task ===")
history = run_epoch(data_gen(V, batch_size=64), model, loss_compute, optimizer, steps=600)

print("=== greedy decode ===")
model.eval()
torch.manual_seed(7)
src = torch.randint(1, V, size=(1, 10))
src[:, 0] = 1
src_mask = (src != 0).unsqueeze(-2)
out = greedy_decode(model, src, src_mask, max_len=src.size(1), start_symbol=1)
print("src:    ", src.tolist()[0])
print("decoded:", out.tolist()[0])
assert torch.equal(out, src), "Expected an exact copy of the test sequence"
```

Example output from one CPU run:

```
=== training on the copy task ===
step  100 | loss/token 1.5495 | lr 1.70e-03
step  200 | loss/token 0.7024 | lr 3.40e-03
step  300 | loss/token 0.2708 | lr 5.10e-03
step  400 | loss/token 0.1778 | lr 4.42e-03
step  500 | loss/token 0.1163 | lr 3.95e-03
step  600 | loss/token 0.1095 | lr 3.61e-03
=== greedy decode ===
src:     [1, 3, 2, 7, 4, 8, 8, 10, 9, 2]
decoded: [1, 3, 2, 7, 4, 8, 8, 10, 9, 2]
```

Three things to observe:

1. **The loss falls** from 1.55 to 0.11 loss/token, and the greedy decode
   **reproduces the source exactly** — the model has learned to copy.
2. **The schedule is visible in the log**: the learning rate rises linearly
   until step 300 ($w$) and decays afterwards. At the peak,
   $\mathrm{lr} = 128^{-1/2} \cdot 300^{-1/2} = 5.10{\times}10^{-3}$ —
   exactly the printed value.
3. The toy task has **no EOS token**, so decoding is capped at the source
   length; real tasks append EOS and stop on it (Eole supports multiple EOS
   IDs via `optional_eos`).

The next cell plots the recorded history (`figures/training_curves.png`):

```python
# --- training curves ---
def moving_average(xs, window=50):
    return [
        sum(xs[max(0, i - window + 1) : i + 1]) / len(xs[max(0, i - window + 1) : i + 1])
        for i in range(len(xs))
    ]


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(history["step"], history["loss"], alpha=0.25, label="per step")
ax1.plot(history["step"], moving_average(history["loss"]), label="50-step average")
ax1.set_xlabel("step")
ax1.set_ylabel("loss / token")
ax1.legend()
ax1.set_title("Copy task training")
ax2.plot(history["step"], history["lr"])
ax2.set_xlabel("step")
ax2.set_ylabel("learning rate")
ax2.set_title("Noam schedule (warmup = 300)")
fig.tight_layout()
fig.savefig("figures/training_curves.png", dpi=150)
plt.close(fig)
```

![Training curves: loss per token falling over 600 steps, and the Noam learning rate rising linearly to the warmup step then decaying as 1/sqrt(step)](figures/training_curves.png)

> **In Eole** — for a translation experiment using Eole, see the
> [WMT17 CPU tutorial](../../recipes/wmt17/README.md): build a vocabulary
> (`eole build_vocab`), train a tiny Transformer (`eole train -config ...`),
> translate (`eole predict`). The config keys map one-to-one onto what this
> document built by hand: `warmup_steps` + `decay_method: noam` (§10.3),
> `label_smoothing` (§10.4), `batch_type` / `batch_size` (§10.1), and
> `normalization` + `accum_count` for the loss normalization — Eole's
> `Trainer._accum_batches` (`training/trainer.py`) accumulates
> several micro-batches per optimizer step and divides each summed loss by
> one group-wide token/sentence count, the production version of
> `SimpleLossCompute`'s `/ norm`:
> ```python
> elif self.config.normalization == "tokens":
>     num_tokens = batch["tgt"][:, 1:].ne(self.train_loss.padding_idx).sum()
>     normalization += num_tokens.item()
>     normalization -= len(batch["tgt"])
> else:
>     normalization += len(batch["tgt"])
> ```

---

## 12. Attention visualization

The original Annotated Transformer ends by *looking* at attention weights —
the best way to build intuition for what the model learned. `MultiHeadedAttention`
stores its last weights in `self.attn`, so we can read them out. The cell
below re-runs the greedy decode of §11 and captures, at every step,
the last decoder layer's cross-attention (target → source) and self-attention
(target → target so far), plus the encoder's self-attention:

```python
# --- attention visualization ---
def greedy_decode_capture(model, src, src_mask, max_len, start_symbol):
    """Same loop as greedy_decode, but records the last layer's attention."""
    memory = model.encode(src, src_mask)
    encoder_attn = model.encoder.layers[-1].self_attn.attn[0].clone()  # (h, S, S)
    ys = torch.full((1, 1), start_symbol, dtype=torch.long)
    cross_steps, self_steps = [], []
    for _ in range(max_len - 1):
        out = model.decode(memory, src_mask, ys, subsequent_mask(ys.size(1)))
        last = model.decoder.layers[-1]
        cross_steps.append(last.src_attn.attn[0, :, -1, :].clone())   # (h, S)
        self_steps.append(last.self_attn.attn[0, :, -1, :].clone())    # (h, t)
        prob = model.generator(out[:, -1])
        ys = torch.cat([ys, prob.argmax(dim=1).view(1, 1)], dim=1)
    cross_attn = torch.stack(cross_steps, dim=1)  # (h, T, S)
    # self-attention key length grows with the prefix: pad steps to a square
    width = max(s.shape[1] for s in self_steps)
    self_attn = torch.zeros(self_steps[0].shape[0], len(self_steps), width)
    for i, s in enumerate(self_steps):
        self_attn[:, i, : s.shape[1]] = s
    return ys, encoder_attn, cross_attn, self_attn


def show_attention(attn, xtokens, ytokens, title, fname):
    assert attn.shape[1:] == (len(ytokens), len(xtokens))
    heads = range(attn.shape[0])
    fig, axes = plt.subplots(1, len(heads), figsize=(3.2 * len(heads), 3.2))
    for ax, h in zip(axes, heads):
        ax.imshow(attn[h].numpy(), cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(xtokens)))
        ax.set_xticklabels(xtokens, fontsize=8)
        ax.set_yticks(range(len(ytokens)))
        ax.set_yticklabels(ytokens, fontsize=8)
        ax.set_title(f"head {h}", fontsize=10)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
```

Running it on the same example as §11 (same seed, same source) and plotting
all four heads:

```python
model.eval()
torch.manual_seed(7)
src = torch.randint(1, V, size=(1, 10))
src[:, 0] = 1
src_mask = (src != 0).unsqueeze(-2)
with torch.no_grad():
    ys, enc_attn, cross_attn, self_attn = greedy_decode_capture(
        model, src, src_mask, max_len=src.size(1), start_symbol=1
    )
src_tokens = src.tolist()[0]
tgt_tokens = ys.tolist()[0]
print("attending to: src", src_tokens, "-> decoded", tgt_tokens)
show_attention(enc_attn, src_tokens, src_tokens,
               "Encoder self-attention, last layer", "figures/attention_encoder.png")
# Row i uses decoder input i to predict token i + 1.
show_attention(cross_attn, src_tokens, tgt_tokens[1:],
               "Decoder cross-attention, last layer", "figures/attention_cross.png")
show_attention(self_attn, tgt_tokens[:-1], tgt_tokens[:-1],
               "Decoder self-attention, last layer", "figures/attention_self.png")
print("figures written to figures/")
```

**Cross-attention.** The decoder makes nine predictions from ten source
tokens. The start symbol is supplied, so the first row is the first predicted
token. The source still includes the start symbol in column zero. Look for a
bright band one column to the right of the main diagonal where the decoder
attends to the matching source position. Different heads can learn different
patterns.

![Decoder cross-attention heatmaps for four heads: a bright band aligns predictions with source tokens after the start symbol](figures/attention_cross.png)

**Encoder self-attention** — no diagonal here, and that is the point: encoder
tokens gather *context* from the whole sentence, and different heads learn
different gathering patterns (some focus on neighbouring positions, others
broadcast widely):

![Encoder self-attention heatmaps: diffuse patterns, different per head, showing tokens gathering context from the whole sentence](figures/attention_encoder.png)

**Decoder self-attention.** Both axes show the decoder inputs, starting
with the start symbol and ending just before the final prediction. The
causal mask allows the diagonal. Each row can attend to its own input and
all earlier inputs. Everything above the diagonal is zero.

![Decoder self-attention heatmaps showing a lower triangle including the diagonal](figures/attention_self.png)

Three patterns, three jobs: **gather context** (encoder), **read the source**
(cross-attention), **respect the past** (decoder self-attention). In large
models the same three figures appear, just richer — the original Annotated
Transformer's visualization section shows them for a real translation model.

> **In Eole** — attention weights are available the same way:
> `MultiHeadedAttention` returns them on the manual path when
> `return_attn=True`, and the decoder packages the last layer's first head as
> `attns["std"]` (`decoders/transformer.py`, `_forward_eager`). Guided
> alignment (§10.5's auxiliary losses) consumes cross-attention weights
> directly. Use `eole predict --attn_debug` to log attention during translation.
> Note the fast SDPA/Flash path returns `attn=None` — weights cost the fused
> kernel its fusion, so Eole only computes them on request.

---

## 13. From toy to production: what changes in Eole

| This document (paper-faithful toy) | Eole (production) |
|---|---|
| Post-norm $\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$ | **Pre-norm** by default; post-norm/parallel/Gemma layouts configurable (`encoders/transformer.py`, `decoders/transformer_layer.py`) |
| `nn.LayerNorm` only | `LayerNorm[...]` registry: standard, FP32, **RMSNorm**, Gemma-RMS (`constants.py`) |
| Sinusoidal positions added to embeddings | Sinusoidal by default, with **RoPE**, learned, relative and ALiBi options (`modules/attention/rope.py`) |
| Manual attention only | Fused **SDPA**/Flash fast path + manual fallback; float32 softmax, scale-before-matmul (`multi_headed_attn.py`) |
| 4 identical projections | Separate Q/K/V/O projections; **GQA/MQA** via `heads_kv`; Q/K norms, gated queries |
| ReLU feed-forward | ReLU by default, with an optional third projection for gated activations such as SwiGLU (`modules/mlp/transformer_mlp.py`) |
| `deepcopy` stacks in `make_model` | Config-driven `build_blocks` + `str2enc`/`str2dec` registries (`models/model.py`) |
| `log_softmax` in the generator + KLDiv label smoothing | Raw logits + `nn.CrossEntropyLoss(label_smoothing=..., reduction="sum")` (`training/loss.py`) |
| Decoder re-computes the whole prefix per token | **KV cache**: one token per step, cross-attention K/V prefilled once (`decoders/kv_cache.py`, `predict/inference.py`) |
| Argmax greedy decode | Pluggable search: greedy/sampling/beam, length & coverage penalties, n-gram blocking (`predict/beam_search.py`) |
| Fixed random batches | Dynamic batching by token budget, transform pipe, numericalization (`inputters/dynamic_iterator.py`) |
| `NoamOpt` wrapper | `Optimizer` + `noam_decay` (same formula) + AMP, grad clipping, distributed sync (`training/optimizers.py`, `training/trainer.py`) |
| — | Everything the toy doesn't have: MoE, quantization, LoRA, vision/audio encoders, speculative decoding, continuous batching, scoring models (see [The Annotated Eole](annotated_eole.md) §13) |

---

## 14. Further reading

- [The Annotated Eole](annotated_eole.md) — the companion course: a guided
  tour of the actual Eole codebase (data pipeline, model assembly, training
  loop, inference), class by class.
- [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) — package map and layering
  rules of the library.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
  (Harvard NLP) — the original inspiration for this document's format,
  including the attention-visualization section mirrored in §12.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — the paper.
- [`recipes/`](../../recipes/README.md) — end-to-end examples with the real
  library (the WMT17 CPU tutorial is the copy task's big sibling).
