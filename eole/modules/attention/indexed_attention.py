"""Causal attention selection over mean-pooled groups of index keys."""

import torch
from torch import nn
from torch.nn import functional as F

from eole.constants import LayerNorm
from .rope import apply_rotary_emb

_ARANGE_CACHE = {}


def _arange_cache(n, device):
    key = (n, device)
    cached = _ARANGE_CACHE.get(key)
    if cached is None:
        cached = torch.arange(n, device=device)
        _ARANGE_CACHE[key] = cached
    return cached


class GroupedKeyIndexer(nn.Module):
    def __init__(self, config, hidden_size, norm, eps, rotary_interleave):
        super().__init__()
        self.group_size = config.group_size
        self.group_budget = config.token_budget // config.group_size
        if not self.group_budget:
            raise ValueError("Indexed attention needs a budget of at least one group")
        self.head_dim = config.head_dim
        self.heads = config.heads
        self.rotary_interleave = rotary_interleave
        self.query_key = nn.Linear(hidden_size, (self.heads + 1) * self.head_dim, bias=False)
        self.query_norm = LayerNorm[norm](self.head_dim, eps=eps)
        self.key_norm = LayerNorm[norm](self.head_dim, eps=eps)
        self.reset_cache()

    def reset_cache(self):
        self.pooled_keys = None
        self.tail = None
        self.tail_positions = None
        self.fixed_pooled = None
        self.fixed_tail = None
        self.fixed_rope = None

    def prepare_fixed_cache(self, capacity, rope, *, dtype):
        groups = (capacity + self.group_size - 1) // self.group_size
        self.fixed_pooled = rope.new_zeros((1, groups, self.head_dim), dtype=dtype)
        self.fixed_tail = rope.new_zeros((1, self.group_size, self.head_dim), dtype=dtype)
        self.fixed_rope = rope.new_zeros((1, rope.size(-1)))
        if self.pooled_keys is not None:
            self.fixed_pooled[:, : self.pooled_keys.size(1)].copy_(self.pooled_keys)
        if self.tail is not None and self.tail.size(1):
            self.fixed_tail[:, : self.tail.size(1)].copy_(self.tail)
            self.fixed_rope.copy_(self.tail_positions[:1])

    def restore_dynamic_cache(self, length):
        groups, tail = divmod(length, self.group_size)
        self.pooled_keys = self.fixed_pooled[:, :groups] if groups else None
        self.tail = self.fixed_tail[:, :tail].clone()
        # Only the first position is used for rotary when this group completes.
        self.tail_positions = self.fixed_rope.expand(tail, -1).clone()
        self.fixed_pooled = self.fixed_tail = self.fixed_rope = None

    def forward_fixed(self, hidden, rope, position, key_length, *, compact=False, projected=None):
        if projected is None:
            projected = self.query_key(hidden)
        projected = projected.reshape(1, 1, self.heads + 1, self.head_dim)
        queries = self.query_norm(projected[:, :, :-1]).contiguous()
        keys = projected[:, :, -1].contiguous()
        slot = position % self.group_size
        group = position // self.group_size
        self.fixed_tail.index_copy_(1, slot, keys)
        self.fixed_rope.copy_(torch.where(slot[:, None] == 0, rope, self.fixed_rope))
        pooled = self.key_norm(self.fixed_tail.float().mean(dim=1, keepdim=True).to(keys.dtype)).unsqueeze(2)
        # The compiled rotary kernel rotates query and key in place, so the
        # discarded side must not alias the buffer we keep.
        queries, _ = apply_rotary_emb(queries, queries.clone(), rope, self.rotary_interleave)
        _, pooled = apply_rotary_emb(pooled.clone(), pooled, self.fixed_rope, self.rotary_interleave)
        self.fixed_pooled.index_copy_(1, group, pooled.squeeze(2))
        selected = self._select(queries, self.fixed_pooled, position, key_length, with_groups=compact)
        if not compact:
            return selected, None
        # Fixed gather positions for the compact decode path: every position of
        # each chosen group plus the query's own (possibly partial) tail group.
        # Shape is static ((budget + 1) * group_size,) so it stays CUDA-graph safe.
        gs = self.group_size
        offsets = _arange_cache(gs, queries.device)
        complete = (position[0] + 1) // gs
        chosen = selected[0, 0][:, None]
        group_pos = torch.where(chosen < complete, chosen * gs + offsets, key_length).flatten()
        tail_pos = complete * gs + offsets
        return None, torch.cat((group_pos, tail_pos))

    def forward(self, hidden, rope, cached, query_positions, key_length, projected=None):
        batch, length, _ = hidden.shape
        if projected is None:
            projected = self.query_key(hidden)
        projected = projected.reshape(batch, length, self.heads + 1, self.head_dim)
        queries = self.query_norm(projected[:, :, :-1])
        keys = projected[:, :, -1]
        grouped_rope = rope
        pooled = self.pooled_keys if cached else None

        if cached and self.tail is not None:
            keys = torch.cat((self.tail, keys), dim=1)
            grouped_rope = torch.cat((self.tail_positions, rope), dim=0)

        group_count = keys.size(1) // self.group_size
        completed = group_count * self.group_size
        queries = queries.contiguous()
        queries, _ = apply_rotary_emb(queries, queries.clone(), rope, self.rotary_interleave)
        if completed:
            new_keys = keys[:, :completed].unflatten(1, (group_count, self.group_size))
            new_keys = self.key_norm(new_keys.float().mean(dim=2).to(keys.dtype)).unsqueeze(2)
            own_rope = grouped_rope[: completed : self.group_size].contiguous()
            new_keys = new_keys.contiguous()
            _, new_keys = apply_rotary_emb(new_keys.clone(), new_keys, own_rope, self.rotary_interleave)
            new_keys = new_keys.squeeze(2)
            pooled = new_keys if pooled is None else torch.cat((pooled, new_keys), dim=1)
        if cached:
            self.pooled_keys = pooled
            self.tail = keys[:, completed:].clone()
            self.tail_positions = grouped_rope[completed:].clone()

        return self._select(queries, pooled, query_positions, key_length)

    def _select(self, queries, pooled, query_positions, key_length, with_groups=False):
        complete_per_query = (query_positions + 1) // self.group_size
        if pooled is None:
            groups = torch.arange(key_length, device=queries.device) // self.group_size
            return (groups[None, :] == complete_per_query[:, None]).unsqueeze(0)
        if (
            with_groups
            and queries.is_cuda
            and not torch.compiler.is_compiling()
            and queries.dtype in (torch.bfloat16, torch.float16)
            and queries.shape[0] == 1
            and queries.shape[1] == 1
        ):
            from eole.triton.index_select import index_select_topk

            # Prefix chunking must not change which groups win equal scores;
            # the kernel breaks ties toward the lowest group index (stable).
            return index_select_topk(queries, pooled, complete_per_query.reshape(1).to(torch.int64), self.group_budget)
        scores = torch.einsum("bqhd,bkd->bqhk", queries.float(), pooled.float()).relu().sum(dim=2)
        candidates = torch.arange(pooled.size(1), device=queries.device)
        valid = candidates[None, :] < complete_per_query[:, None]
        scores = scores.masked_fill(~valid, -torch.inf)
        # Prefix chunking must not change which groups win equal scores.
        chosen = scores.argsort(dim=-1, descending=True, stable=True)[..., : self.group_budget]
        if with_groups:
            return chosen
        groups = torch.arange(key_length, device=queries.device) // self.group_size
        tail = groups[None, :] == complete_per_query[:, None]
        selected = torch.zeros_like(scores, dtype=torch.bool)
        selected.scatter_(-1, chosen, chosen < complete_per_query[None, :, None])
        selected_keys = selected.index_select(-1, groups.clamp_max(pooled.size(1) - 1))
        complete_keys = groups[None, None, :] < complete_per_query[None, :, None]
        mask = tail.unsqueeze(0) | (selected_keys & complete_keys)
        return mask


def forward_indexed_attention(
    attn,
    hidden,
    query,
    key,
    value,
    *,
    attn_mask,
    return_attn,
    position_embeddings,
    cache_seqlens,
    cache_slice,
    pos_ids_2d,
    fixed_index_cache,
):
    """Attention restricted to the key groups the indexer selected.

    Everything this needs -- the indexer, the fixed-cache layout, the fp8 KV
    scales -- is unknown to the dense attention path, so it lives here and
    ``SelfMHA.forward`` keeps a single dispatch line.
    """
    from .multi_headed_attn import blhd_to_bld  # local: circular at import time

    cached = attn.kcache is not None
    if position_embeddings is None or pos_ids_2d is not None:
        raise ValueError("Grouped index attention requires text RoPE positions")
    if cached:
        if cache_slice is None:
            raise ValueError("Grouped index attention requires position-indexed KV updates")
        positions = cache_slice
        active_length = attn.kcache.size(1) if fixed_index_cache else int(cache_seqlens[0]) + query.size(1)
    else:
        positions = torch.arange(query.size(1), device=query.device)
        active_length = query.size(1)
    indexer_projected = getattr(attn, "_kvq_indexer", None)
    if fixed_index_cache:
        selected, gather_pos = attn.indexer.forward_fixed(
            hidden,
            position_embeddings,
            positions,
            active_length,
            compact=cached and query.size(1) == 1 and not return_attn,
            projected=indexer_projected,
        )
    else:
        selected = attn.indexer(
            hidden, position_embeddings, cached, positions, active_length, projected=indexer_projected
        )
        gather_pos = None
    if cached:
        fp8_scales = getattr(attn, "_fp8_kv_scales", None)
        if fp8_scales is not None:
            # Indexed attention writes the cache itself; quantize on the
            # way in exactly like the fp8_kv append kernel does.
            attn.kcache[:, cache_slice, :, :] = (key * fp8_scales[0]).to(torch.float8_e4m3fn)
            attn.vcache[:, cache_slice, :, :] = (value * fp8_scales[1]).to(torch.float8_e4m3fn)
        else:
            attn._update_cache_w_inputs(query, key, value, cache_seqlens, cache_slice)
        if gather_pos is not None:
            # Compact decode: attend only to the indexer-selected
            # positions instead of the whole allocated cache. The gather
            # length is static, so this stays CUDA-graph safe, and the
            # KV traffic no longer scales with the context capacity.
            pos = gather_pos.clamp_max(active_length - 1)
            key = attn.kcache[0].index_select(0, pos).unsqueeze(0)
            value = attn.vcache[0].index_select(0, pos).unsqueeze(0)
            if fp8_scales is not None:
                key = (key.float() / fp8_scales[0]).to(query.dtype)
                value = (value.float() / fp8_scales[1]).to(query.dtype)
            compact = (gather_pos <= positions[0]) & (gather_pos < active_length)
            indexed_mask = compact.view(1, 1, 1, pos.numel())
            if attn_mask is not None:
                indexed_mask = indexed_mask & attn_mask[..., pos]
            if (
                key.is_cuda
                and not torch.is_grad_enabled()
                and attn.parallel_gpu == 1
                and key.dtype in (torch.bfloat16, torch.float16)
            ):
                # Fused sparse-attention kernel over the compact gather:
                # ~3x faster than masked SDPA at this size.
                from eole.triton.qsa_decode import qsa_decode

                context = qsa_decode(
                    query,
                    key,
                    value,
                    indexed_mask,
                    attn.dim_per_head**-0.5 if attn.scale is None else attn.scale,
                )
                context = blhd_to_bld(context)
                if attn.q_gating and hasattr(attn, "_attn_gate"):
                    context = context * attn._attn_gate
                return attn.final_linear(context), None
        else:
            selected = selected.unsqueeze(1)
            causal = torch.arange(active_length, device=query.device) <= positions[:, None]
            indexed_mask = selected & causal
            if attn_mask is not None:
                indexed_mask = indexed_mask & attn_mask[..., :active_length]
            key = attn.kcache[:, :active_length]
            value = attn.vcache[:, :active_length]
            if fp8_scales is not None:
                key = (key.float() / fp8_scales[0]).to(query.dtype)
                value = (value.float() / fp8_scales[1]).to(query.dtype)
    else:
        selected = selected.unsqueeze(1)
        causal = torch.arange(active_length, device=query.device) <= positions[:, None]
        indexed_mask = selected & causal
        if attn_mask is not None:
            indexed_mask = indexed_mask & attn_mask[..., :active_length]
    output, weights = attn._compute_attention(key, value, query, indexed_mask, return_attn, cache_seqlens)
    if not return_attn:
        weights = None
    elif cached:
        weights = F.pad(weights, (0, attn.kcache.size(1) - active_length))
    return output, weights
