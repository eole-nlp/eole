"""Short BF16 Gated DeltaNet verification with decode-equivalent cache rounding.

One warp carries eight value columns for one batch row and head. Keep the
matrix on chip across tokens, but emulate the cache store after computing
each output. This kernel specializes in 128-wide heads.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _verify(Q, K, V, G, Beta, State, Y, Final, steps, heads: tl.constexpr, scale):
    block = tl.program_id(0)
    bh = block // 16
    ks = tl.arange(0, 128)
    vs = (block % 16) * 8 + tl.arange(0, 8)
    idx = bh * (128 * 128) + ks[:, None] * 128 + vs[None, :]
    state = tl.load(State + idx).to(tl.float32)
    for i in range(steps):
        pos = (bh // heads * steps + i) * heads + bh % heads
        q = tl.load(Q + pos * 128 + ks).to(tl.float32)
        k = tl.load(K + pos * 128 + ks).to(tl.float32)
        v = tl.load(V + pos * 128 + vs).to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6) * scale
        k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
        state *= tl.exp(tl.load(G + pos).to(tl.float32))
        update = (v - tl.sum(state * k[:, None], 0)) * tl.load(Beta + pos).to(tl.float32)
        state += k[:, None] * update[None, :]
        tl.store(Y + pos * 128 + vs, tl.sum(state * q[:, None], 0))
        # The current output sees the full update. Only the next token reads BF16.
        state = state.to(tl.bfloat16).to(tl.float32)
    tl.store(Final + idx, state)


def try_verify(q, k, v, g, beta, state):
    """Return None for layouts that require the decode kernel fallback."""
    if not (
        q.is_cuda
        and q.ndim == 4
        and q.shape[-1] == 128
        and q.shape == k.shape == v.shape
        and g.shape == beta.shape == q.shape[:-1]
        and state.shape == (q.size(0), q.size(2), 128, 128)
        and state.dtype == q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16
        and g.dtype == torch.float32
        and q.device == k.device == v.device == g.device == beta.device == state.device
    ):
        return None
    q, k, v, g, beta, state = (x.contiguous() for x in (q, k, v, g, beta, state))
    y = torch.empty_like(v)
    final = torch.empty_like(state)
    b, t, h, _ = v.shape
    _verify[(b * h * 16,)](q, k, v, g, beta, state, y, final, t, h, 128**-0.5, num_warps=1, num_stages=3)
    return y, final
