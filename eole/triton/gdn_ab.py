"""Paired BF16 GDN A/B projections for single-token decode and verification."""

import torch
import triton
import triton.language as tl


@triton.jit
def _single_row(X, W, Y, K: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0)
    row = tl.program_id(1)
    k = tl.arange(0, BK)
    x = tl.load(X + row * K + k, k < K, other=0).to(tl.float32)
    w = tl.load(W + n * K + k, k < K, other=0).to(tl.float32)
    tl.store(Y + row * tl.num_programs(0) + n, tl.sum(x * w, axis=0))


def project_ab(inputs, weight):
    n, k = weight.shape
    rows = inputs.shape[1]
    output = torch.empty((1, rows, n), device=inputs.device, dtype=inputs.dtype)
    # Keep exactly the same reduction tree for each decode and verifier row.
    _single_row[(n, rows)](inputs, weight, output, k, triton.next_power_of_2(k), num_warps=4)
    return output
