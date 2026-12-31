"""KV-cache lifetime for the transformer decoder.

``_init_cache`` allocates one cache per layer, ``_extend_cache`` grows them when
shapes are dynamic, and ``_disable_cache`` releases them. All three walk the
decoder's own layers and caches, hence the mixin.

``_can_use_flash_cache`` deliberately stays in ``transformer.py``: it reads the
module-level ``_FLASH_ATTN_AVAILABLE`` flag that callers patch.
"""

import torch


class KVCacheMixin:
    """Allocates, grows and releases the per-layer KV caches."""

    def _init_cache(self, emb, pad_mask, enc_out=None):
        self._reset_decode_graph()
        self._extended_prepared = False
        if self.ngram_stager is not None:
            self.ngram_stager.reset()
        b, l, d = emb.size()
        if self.has_extended_cache and (b != 1 or self._graph_parallel_gpu != 1):
            raise ValueError("This decoder cache requires single-sequence, single-device inference")
        device = emb.device
        dtype = emb.dtype
        if torch.is_autocast_enabled(device.type):
            dtype = torch.get_autocast_dtype(device.type)

        if getattr(self, "layer_schedule", None) is not None:
            self._visit_caches = self.layer_schedule.new_cache()
            self._fixed_visits = False
            self.cache_seqlens = torch.zeros((b,), device=device, dtype=torch.int64)
            return
        self.flash = not self.has_indexed_attention and self._can_use_flash_cache(dtype, device)

        if self.dynamic_shapes:
            self.cache_len_tgt = l  # kv cache starts at target length and grows
            if self.flash and l == 1:
                # FlashAttention folds grouped query heads into the sequence dimension
                # for single-token decode. Its initial cache must fit that group.
                for layer in self.transformer_layers:
                    attn = layer.self_attn
                    if attn is not None:
                        self.cache_len_tgt = max(self.cache_len_tgt, attn.heads // attn.heads_kv)
        else:
            self.cache_len_tgt = self.kvcache_maxsize  # kv cache is set to max and remains static

        hybrid_storage = getattr(self, "_hybrid_cache_storage", None)
        if hybrid_storage is not None:
            hybrid_storage.begin((b, self.cache_len_tgt, dtype, device))

        # We find the index of the first non-pad token (the first '0' or 'False')
        # If the first token is NOT a pad, this returns 0.
        mask_int = pad_mask.squeeze(1).to(torch.int8)
        left_pad_counts = mask_int.argmin(dim=-1).to(torch.int32)
        # Check if the VERY FIRST token is actually a pad.
        # This boolean tensor tells us if left-padding actually exists.
        is_left_padded = pad_mask[:, 0, 0]
        cache_leftpad = torch.where(is_left_padded, left_pad_counts, 0)
        if hybrid_storage is not None:
            owned_leftpad = hybrid_storage.zeros("leftpad", (b,), dtype=torch.int32, device=device)
            owned_leftpad.copy_(cache_leftpad)
            cache_leftpad = owned_leftpad
        self.position_indices = torch.arange(self.cache_len_tgt, device=device).unsqueeze(0)
        # If cache_leftpad is 0, this mask will effectively do nothing
        self.left_pad_attn_mask = self.position_indices >= cache_leftpad.view(-1, 1)
        self.cache_seqlens = torch.zeros((b,), device=device, dtype=torch.int32)

        for index, layer in enumerate(self.transformer_layers):
            ngram = getattr(layer, "ngram_embedding", None)
            if ngram is not None:
                ngram.reset_cache()
            if getattr(layer.self_attn, "indexer", None) is not None:
                layer.self_attn.indexer.reset_cache()
            if layer.layer_type == "linear_attention":
                attention = layer.linear_attn
                shapes = {
                    "conv_state": (b, attention.conv_dim, attention.conv_kernel_size),
                    "recurrent_state": (b, attention.num_v_heads, attention.head_k_dim, attention.head_v_dim),
                }
            else:
                attention = layer.self_attn
                heads_kv = attention.heads_kv // attention.parallel_gpu
                shape = (b, self.cache_len_tgt, heads_kv, attention.dim_per_head)
                shapes = {"kcache": shape, "vcache": shape}
            cache_dtype = torch.float8_e4m3fn if getattr(attention, "_fp8_kv_scales", None) else dtype
            for name, shape in shapes.items():
                state_dtype = (attention.recurrent_dtype or cache_dtype) if name == "recurrent_state" else cache_dtype
                if hybrid_storage is not None:
                    cache = hybrid_storage.zeros((index, name), shape, dtype=state_dtype, device=device)
                    setattr(attention, name, cache)
                else:
                    cache = getattr(attention, name, None)
                    if (
                        layer.layer_type != "linear_attention"
                        and isinstance(cache, torch.Tensor)
                        and cache.shape == shape
                        and cache.dtype == cache_dtype
                        and cache.device == device
                    ):
                        cache.zero_()
                    else:
                        setattr(attention, name, torch.zeros(shape, dtype=state_dtype, device=device))
            if layer.layer_type != "linear_attention":
                attention.cache_leftpad = cache_leftpad
                if getattr(layer, "merged_attention", False):
                    attention.source_kv = attention.project_source(enc_out)
                elif layer.context_attn:
                    layer.context_attn._prefill_cache(enc_out)

    def _extend_cache(self, threshold=1, addzeros=32):
        if getattr(self, "layer_schedule", None) is not None:
            return  # The visit state owns its cache geometry.
        if self.dynamic_shapes and (self.cache_len_tgt - self.cache_seqlens[0].item()) < threshold:
            for layer in self.transformer_layers:
                if layer.layer_type == "linear_attention":
                    continue
                b, l, h, d = layer.self_attn.kcache.shape
                extend = torch.zeros(
                    b, addzeros, h, d, device=layer.self_attn.kcache.device, dtype=layer.self_attn.kcache.dtype
                )
                layer.self_attn.kcache = torch.cat([layer.self_attn.kcache, extend], dim=1)
                layer.self_attn.vcache = torch.cat([layer.self_attn.vcache, extend], dim=1)
            self.cache_len_tgt += addzeros
            self.position_indices = torch.arange(self.cache_len_tgt, device=layer.self_attn.kcache.device).unsqueeze(0)
            b, _ = self.left_pad_attn_mask.shape
            extend = torch.ones(b, addzeros, device=self.left_pad_attn_mask.device, dtype=torch.bool)
            self.left_pad_attn_mask = torch.cat([self.left_pad_attn_mask, extend], dim=1)

    def _disable_cache(self):
        self._reset_decode_graph()
        self._extended_sampler = None
        self._extended_prepared = False
        if self.ngram_stager is not None:
            self.ngram_stager.reset()
        self.left_pad_attn_mask = None
        self.cache_seqlens = None
        self.flash = False
        if getattr(self, "layer_schedule", None) is not None:
            self._visit_caches = None
            self._saved_visits = None
            self._fixed_visits = False
            return
        for layer in self.transformer_layers:
            ngram = getattr(layer, "ngram_embedding", None)
            if ngram is not None:
                ngram.reset_cache()
            if getattr(layer.self_attn, "indexer", None) is not None:
                layer.self_attn.indexer.reset_cache()
            if layer.layer_type == "linear_attention":
                layer.linear_attn.conv_state = None
                layer.linear_attn.recurrent_state = None
            else:
                layer.self_attn.kcache, layer.self_attn.vcache = None, None
                layer.self_attn.cache_leftpad = None
                if getattr(layer, "merged_attention", False):
                    layer.self_attn.source_kv = None
                if layer.context_attn:
                    layer.context_attn.kcache, layer.context_attn.vcache = None, None
