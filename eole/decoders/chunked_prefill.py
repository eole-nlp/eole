"""Chunked prefill for the transformer decoder.

A long prefill is processed in windows so each token only attends to positions
inside its causal window, and chunks already seen for the same token prefix can
be restored from the prefill cache instead of being recomputed.
"""

import torch


def _prefill_chunk_length(decoder):
    if getattr(decoder, "layer_schedule", None) is not None:
        return min(decoder.sliding_window, decoder.prefill_chunk_size or 128)
    return decoder.sliding_window if decoder.sliding_window > 0 else decoder.prefill_chunk_size


class ChunkedPrefillMixin:
    """Runs a long prefill in windows, optionally served from the prefill cache."""

    def _forward_chunked_prefill(self, emb, src_ids=None, **kwargs):
        """Process a long prefill sequence in chunks.

        When ``sliding_window > 0`` and the input sequence is longer than the
        window, processing the full sequence as a single forward pass would
        allow early tokens to attend to positions they cannot see during
        generation.  When ``prefill_chunk_size > 0`` (and no sliding window is
        active), this method is also used to split long prompts so that their
        KV computations can be cached and reused across requests.

        The sequence is split into consecutive chunks of ``chunk_size`` tokens
        (the last chunk may be shorter) and ``_forward_eager`` is run on each
        chunk so that every token attends only to the positions inside its
        causal window.

        When a :class:`~eole.modules.attention.prefill_cache.PrefillCache` is attached to
        this decoder (``self._prefill_cache is not None``), the output embeddings
        and per-layer state tensors for each chunk are cached on CPU.  On
        subsequent calls whose token prefix produces the same rolling hash, the
        cached data is restored directly into the running cache buffers so that
        the transformer forward pass is skipped entirely for those chunks.

        **What is cached per layer:**

        * Standard attention layers: position-indexed KV slices
          ``(kcache[b, start:end], vcache[b, start:end])``.
        * Linear attention (GatedDeltaNet) layers: the accumulated
          ``conv_state[b]`` and ``recurrent_state[b]`` *after* this chunk.
          These states are a deterministic function of the entire prefix, so
          two requests sharing the same prefix will have identical states at
          every chunk boundary and restoration is safe.

        **Batch size > 1:** cache keys are computed independently for every
        sequence in the batch.  If *all* B sequences produce a cache hit for
        a given chunk, ``_forward_eager`` is skipped for that chunk entirely.
        If any sequence misses, ``_forward_eager`` runs for the whole batch
        and all B results are stored (or overwritten) in the cache.

        The only case where caching is unconditionally disabled is when
        image-token sequences are present, because their attention patterns
        depend on pixel-layout information that is not captured by the
        token-ID hash.

        The KV cache is filled incrementally: after chunk *k* the cache holds
        keys/values for positions ``0 … (k+1)*chunk_size - 1``.

        Args:
            emb (Tensor): ``(B, S, hidden_size)`` prefill embeddings.
            src_ids (Tensor, optional): ``(B, S)`` integer token IDs
                corresponding to *emb*.  Required for cache key computation;
                if ``None``, caching is skipped for the entire prefill.
            **kwargs: forwarded to ``_forward_eager`` unchanged except that
                ``tgt_pad_mask`` is sliced per chunk, ``image_locations`` is
                always passed as the full ``(B, S_full)`` tensor so that
                ``_update_causal_mask`` (called inside ``_forward_eager``) can
                correctly compute cross-chunk image-to-image attention using
                absolute query positions, and ``prefix_len`` is forwarded to
                every chunk unchanged.

        Returns:
            (Tensor, dict): concatenated hidden-state output over all chunks
                and an attention dict whose tensors are concatenated across
                all chunks along the query (tgt) dimension.  Chunks served
                from cache contribute no attention tensors.
        """
        B, S, _ = emb.size()
        # Sliding window takes priority as the chunk size because it is a
        # correctness constraint; prefill_chunk_size is an optional knob.
        chunk_size = _prefill_chunk_length(self)

        tgt_pad_mask_full = kwargs.pop("tgt_pad_mask")
        # Extract image_locations and prefix_len so we can distribute them
        # correctly to each chunk (see per-chunk handling below).
        image_locations = kwargs.pop("image_locations", None)
        prefix_len = kwargs.pop("prefix_len", None)
        return_attn = kwargs.get("return_attn", False) or kwargs.get("with_align", False)

        # Caching is disabled only when image tokens are present (their
        # attention patterns depend on pixel-layout info not captured by
        # the token-ID hash) or when no token IDs were supplied for hashing.
        # Batch size > 1 and hybrid linear-attention models are both
        # supported: see docstring for the full strategy.
        use_cache = (
            self._prefill_cache is not None and src_ids is not None and image_locations is None and not return_attn
        )

        dflash2_features = []
        dflash2_window = getattr(self, "_dflash2_window", 0)
        if dflash2_window:
            # Prefix-cache entries contain final hidden states, not feature taps.
            use_cache = False
        dspark_features = []
        all_emb_chunks = []
        all_std_attns = []
        all_align_attns = []
        all_cross_attns_layers = None  # list-of-lists, one inner list per layer

        # Per-sequence rolling hash keys — one entry per batch element.
        # Starts as None for every sequence; updated after each chunk so that
        # chunk k+1's key depends on chunk k's key (rolling hash).
        prev_keys = [None] * B

        for start in range(0, S, chunk_size):
            end = min(start + chunk_size, S)
            chunk_len = end - start

            # ----------------------------------------------------------
            # Try to serve this chunk from the prefill KV cache.
            # ----------------------------------------------------------
            cache_keys = None
            if use_cache:
                src_ids_chunk_cpu = src_ids[:, start:end].cpu()
                # Compute an independent rolling-hash key for each sequence.
                cache_keys = [self._prefill_cache.compute_key(src_ids_chunk_cpu[b], prev_keys[b]) for b in range(B)]
                # A "full hit" means every sequence in the batch has a valid
                # cache entry so _forward_eager can be skipped entirely.
                cached_results = [self._prefill_cache.get(k) for k in cache_keys]
                if all(r is not None for r in cached_results):
                    device = emb.device
                    dtype = emb.dtype
                    emb_outs = []
                    for b, cached in enumerate(cached_results):
                        emb_out_cpu, kv_slices = cached
                        emb_outs.append(emb_out_cpu.to(device=device, dtype=dtype))
                        for layer_idx, layer in enumerate(self.transformer_layers):
                            layer_state = kv_slices[layer_idx]
                            if layer_state is None:
                                continue
                            if layer.layer_type == "linear_attention":
                                # Restore accumulated conv and recurrent states.
                                conv_cpu, rec_cpu = layer_state
                                layer.linear_attn.conv_state[b] = conv_cpu.to(device=device, dtype=dtype)
                                layer.linear_attn.recurrent_state[b] = rec_cpu.to(device=device, dtype=dtype)
                            else:
                                # Restore position-indexed KV slices.
                                k_cpu, v_cpu = layer_state
                                layer.self_attn.kcache[b, start:end, :, :] = k_cpu.to(device=device, dtype=dtype)
                                layer.self_attn.vcache[b, start:end, :, :] = v_cpu.to(device=device, dtype=dtype)
                    # Reassemble batch dimension: list of (chunk_len, hidden)
                    # → (B, chunk_len, hidden).
                    emb_chunk_out = torch.stack(emb_outs, dim=0)
                    all_emb_chunks.append(emb_chunk_out)
                    self.cache_seqlens.add_(chunk_len)
                    prev_keys = list(cache_keys)
                    continue  # skip _forward_eager for this chunk

            # ----------------------------------------------------------
            # Cache miss (or caching disabled): run the forward pass.
            # ----------------------------------------------------------
            emb_chunk = emb[:, start:end, :]
            pad_mask_chunk = tgt_pad_mask_full[:, :, start:end]

            chunk_kwargs = dict(kwargs)
            chunk_kwargs["tgt_pad_mask"] = pad_mask_chunk
            if self.requires_token_ids:
                chunk_kwargs["token_ids"] = src_ids[:, start:end]
            if kwargs.get("pos_ids_2d") is not None:
                # Vision positions are (B, S, axes); each chunk must receive
                # only its own positions, retaining their absolute values.
                chunk_kwargs["pos_ids_2d"] = kwargs["pos_ids_2d"][:, start:end]

            if image_locations is not None:
                # Always pass the full image_locations tensor; _forward_eager
                # will slice query positions using absolute indices when it
                # calls _update_causal_mask for cross-chunk image-to-image
                # attention.
                chunk_kwargs["image_locations"] = image_locations

            if prefix_len is not None:
                # prefix_len is passed to every chunk unchanged; _chunk_attn_mask
                # uses absolute positions so prefix tokens beyond the first chunk
                # are handled correctly in all chunks.
                chunk_kwargs["prefix_len"] = prefix_len

            emb_chunk_out, chunk_attns = self._forward_eager(emb_chunk, **chunk_kwargs)
            all_emb_chunks.append(emb_chunk_out)
            if "dspark_features" in chunk_attns:
                dspark_features.append(chunk_attns["dspark_features"])
            if dflash2_window:
                dflash2_features.append(chunk_attns["dflash2_features"])
                dflash2_features = [torch.cat(dflash2_features, dim=1)[:, -dflash2_window:].clone()]

            # ----------------------------------------------------------
            # Store each sequence's result in the prefill KV cache.
            # For partial hits (some sequences had a cache entry, some did
            # not), all B results are stored; existing entries are
            # overwritten with the same values (idempotent).
            # ----------------------------------------------------------
            if cache_keys is not None:
                for b in range(B):
                    kv_slices = []
                    for layer in self.transformer_layers:
                        if layer.layer_type == "linear_attention":
                            # Cache end-of-chunk linear-attention states.
                            # These represent the fully accumulated conv and
                            # recurrent state after processing tokens 0..end-1.
                            conv_slice = layer.linear_attn.conv_state[b].clone()
                            rec_slice = layer.linear_attn.recurrent_state[b].clone()
                            kv_slices.append((conv_slice, rec_slice))
                        else:
                            k_slice = layer.self_attn.kcache[b, start:end, :, :].clone()
                            v_slice = layer.self_attn.vcache[b, start:end, :, :].clone()
                            kv_slices.append((k_slice, v_slice))
                    self._prefill_cache.put(cache_keys[b], emb_chunk_out[b].detach(), kv_slices)

            if cache_keys is not None:
                prev_keys = list(cache_keys)

            if chunk_attns.get("std") is not None:
                all_std_attns.append(chunk_attns["std"])
            if chunk_attns.get("align") is not None:
                all_align_attns.append(chunk_attns["align"])
            if chunk_attns.get("cross_attns") is not None:
                if all_cross_attns_layers is None:
                    all_cross_attns_layers = [[] for _ in chunk_attns["cross_attns"]]
                for li, layer_attn in enumerate(chunk_attns["cross_attns"]):
                    all_cross_attns_layers[li].append(layer_attn)

        # Merge per-chunk attention tensors along the query (tgt) dimension.
        attns = {"std": torch.cat(all_std_attns, dim=1) if all_std_attns else None}
        if all_align_attns:
            attns["align"] = torch.cat(all_align_attns, dim=1)
        if all_cross_attns_layers is not None:
            attns["cross_attns"] = [torch.cat(layer_chunks, dim=2) for layer_chunks in all_cross_attns_layers]

        if dflash2_features:
            attns["dflash2_features"] = dflash2_features[0]
        if dspark_features:
            attns["dspark_features"] = torch.cat(dspark_features, dim=1)
        return torch.cat(all_emb_chunks, dim=1), attns
