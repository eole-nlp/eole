"""Fixed-buffer DSpark context updates and complete drafting in one CUDA graph."""

import weakref

import torch

from eole.modules.speculation.dspark import DSparkDrafter, _norm
from eole.decoders.decoder_graph import DecoderGraph


class DSparkGraph:
    """Only committed target features enter these caches; proposals need no rollback."""

    def __init__(self, drafter, target, capacity):
        self.drafter = weakref.proxy(drafter)
        self.target = weakref.ref(target)
        self.capacity = capacity
        cfg = drafter.config
        device = drafter.mask_embed.device
        self.features = drafter.mask_embed.new_zeros((1, cfg.block_size, len(cfg.target_visits) * cfg.hidden_size))
        self.anchor = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.metadata = torch.zeros(4, dtype=torch.long, device=device)
        self.host_metadata = torch.zeros(4, dtype=torch.long, pin_memory=True)
        self.last_feature = drafter.mask_embed.new_zeros((1, 1, cfg.hidden_size))
        self.caches = []
        for i in range(cfg.layers):
            size = min(capacity, cfg.sliding_window) if i in cfg.local_layers else capacity
            k = drafter.mask_embed.new_zeros((1, cfg.kv_heads, size, cfg.head_dim))
            self.caches.append((k, torch.zeros_like(k), torch.full((size,), -1, device=device, dtype=torch.long)))
        self.graph = DecoderGraph(self.run, self.run)
        self.reset()

    def reset(self):
        self.has_prefix = False
        self.pending = None
        for k, v, positions in self.caches:
            positions.fill_(-1)

    def initialize(self, start):
        for (key, value), (kc, vc, positions) in zip(self.drafter.cache, self.caches):
            length = key.size(1)
            absolute = torch.arange(start - length, start, device=key.device)
            slots = absolute.remainder(kc.size(2))
            kc.index_copy_(2, slots, key.transpose(1, 2))
            vc.index_copy_(2, slots, value.transpose(1, 2))
            positions.index_copy_(0, slots, absolute)
        self.last_feature.copy_(self.drafter.last_feature)
        self.has_prefix = True

    def draft(self, anchor, start):
        if self.target() is None:
            raise RuntimeError("DSpark target model was released")
        count, context_start = 0, start
        if self.pending is not None:
            features, context_start = self.pending
            count = features.size(1)
            if count > self.features.size(1):
                raise ValueError("DSpark context update exceeds its verification block")
            self.features[:, :count].copy_(features)
        self.pending = None
        self.anchor.copy_(anchor)
        # Generation consumes proposals before calling again, synchronizing the previous copy.
        self.host_metadata[:] = torch.tensor([start, 0, context_start, count])
        self.metadata.copy_(self.host_metadata, non_blocking=True)
        return self.graph(self.features, tgt_pad_mask=self.metadata)

    def run(self, features, *, tgt_pad_mask):
        from eole.triton.dflash2 import put_kv, put_positions

        cfg = self.drafter.config
        meta = tgt_pad_mask
        targets = features.unflatten(-1, (len(cfg.target_visits), -1)).float()
        context_rope = self.drafter._rope(
            meta[2] + torch.arange(cfg.block_size, device=features.device), features.device
        )
        caches = []
        for i, (layer, (kc, vc, positions)) in enumerate(zip(self.drafter.layers, self.caches)):
            mixed = (targets * self.drafter.mix_weights[i, :, None]).sum(-2)
            hidden = _norm(mixed, layer.dflare_norm).to(features.dtype)
            key, value = layer.self_attn.context_kv(hidden, context_rope)
            k, v = key.transpose(1, 2), value.transpose(1, 2)
            # Reuse the tested masked ring appends; they accept strided token-major buffers.
            put_kv[(cfg.kv_heads * cfg.block_size, 1)](
                k,
                v,
                kc,
                vc,
                meta,
                *k.stride()[:3],
                *v.stride()[:3],
                kc.size(2),
                cfg.block_size,
                cfg.head_dim,
                cfg.kv_heads,
            )
            put_positions[(1, 1)](positions, meta, kc.size(2), cfg.block_size)
            valid = (positions >= 0) & (positions < meta[0])
            if i in cfg.local_layers:
                valid = valid & (positions >= meta[0] - cfg.sliding_window)
            caches.append((kc.transpose(1, 2), vc.transpose(1, 2), valid))
        last_index = (meta[3:4] - 1).clamp(min=0)
        last = targets.index_select(1, last_index)
        last = (last * self.drafter.mix_weights[-1, :, None]).sum(-2)
        last = _norm(last, self.drafter.markov_head.dflare_norm).to(features.dtype)
        self.last_feature.copy_(torch.where(meta[3] > 0, last, self.last_feature))
        target = self.target()
        if target is None:
            raise RuntimeError("DSpark target model was released")
        hidden = target.decoder.layer_schedule.normalize_embedding(target.tgt_emb(self.anchor))
        hidden = torch.cat((hidden, self.drafter.mask_embed.expand(1, cfg.block_size - 1, -1)), dim=1)
        rope = self.drafter._rope(meta[0] + torch.arange(cfg.block_size, device=features.device), features.device)
        for layer, cache in zip(self.drafter.layers, caches):
            hidden = layer(hidden, rope, cache)
        return self.drafter.markov_head.propose(
            _norm(hidden[:, 1:], self.drafter.norm), self.last_feature, self.anchor, target.generator
        )


class DSparkGraphDrafter(DSparkDrafter):
    """Reuse the drafter weights and keep graph state with the prediction adapter."""

    def reset(self):
        super().reset()
        if getattr(self, "_graph_state", None) is not None:
            self._graph_state.reset()

    def set_context(self, features, start):
        state = getattr(self, "_graph_state", None)
        if state is not None and state.has_prefix:
            state.pending = (features, start)
            return
        super().set_context(features, start)

    def draft(self, target, anchor, start, count):
        if not anchor.is_cuda:
            return super().draft(target, anchor, start, count)
        capacity = target.decoder._loop_cache_capacity
        state = getattr(self, "_graph_state", None)
        if state is None or state.capacity != capacity:
            self._graph_state = state = DSparkGraph(self, target, capacity)
        if not state.has_prefix:
            state.initialize(start)
        return state.draft(anchor, start)[:count]
