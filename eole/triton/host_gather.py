"""Read selected rows directly from CUDA-mapped, pinned host shards."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_bytes(IDS, STARTS, PTRS, OUT, SHARDS: tl.constexpr, WIDTH: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    index = tl.load(IDS + row)
    shard = tl.arange(0, S)
    starts = tl.load(STARTS + shard, shard < SHARDS, 0)
    owner = tl.max(tl.where((shard < SHARDS) & (starts <= index), shard, 0), axis=0)
    start = tl.load(STARTS + owner)
    end = tl.load(STARTS + owner + 1)
    ptr = tl.load(PTRS + owner).to(tl.pointer_type(tl.uint8))
    col = tl.arange(0, B)
    data = tl.load(ptr + (index - start) * WIDTH + col, (col < WIDTH) & (index >= start) & (index < end), 0)
    tl.store(OUT + row * WIDTH + col, data, col < WIDTH)


def gather_host_rows(ids, starts, pointers, *, width, dtype):
    """The owner must keep every pinned allocation alive through graph replay."""
    out = ids.new_empty((ids.numel(), width), dtype=dtype)
    raw = out.view(torch.uint8)
    width_bytes = raw.size(1)
    shards = pointers.numel()
    _gather_bytes[(ids.numel(),)](
        ids.contiguous(),
        starts,
        pointers,
        raw,
        shards,
        width_bytes,
        triton.next_power_of_2(shards),
        triton.next_power_of_2(width_bytes),
        num_warps=4,
    )
    return out
