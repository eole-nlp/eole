"""Attention masks for the transformer decoder.

Each builder reads the decoder's configuration (cache size, sliding window, LM
type, prefix lengths) through ``self``, so they live in a mixin that
:class:`~eole.decoders.transformer.TransformerDecoder` inherits and stay one
method call away from the code that passes the mask down.
"""

import torch


class AttnMaskMixin:
    """Builds the causal, image-aware and chunked-prefill attention masks."""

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
            # Use "- sliding_window + 1" to match the chunked-prefill path
            # (_chunk_attn_mask: k >= q - sliding_window + 1) and the single-step
            # decoding path (start = current_step - sliding_window + 1), giving a
            # window of exactly sliding_window tokens (not sliding_window + 1).
            future_mask = future_mask.triu_(-(self.sliding_window - 1))

        future_mask = future_mask.unsqueeze(0).expand(B, -1, -1)  # (B, MAX_T, MAX_T)
        future_mask = future_mask[:, :seq_len, :]  # (B, seq_len, MAX_T)

        if self.LM_type == "prefix" and prefix_len is not None:
            idx = torch.arange(MAX_T, device=device)
            block = (idx.view(1, MAX_T, 1) < prefix_len.view(B, 1, 1)) & (
                idx.view(1, 1, MAX_T) < prefix_len.view(B, 1, 1)
            )
            future_mask = torch.where(block, torch.ones_like(future_mask), future_mask)

        tgt_pad_mask_full = torch.zeros((B, MAX_T), dtype=torch.bool, device=device)
        tgt_pad_mask_full[:, :seq_len] = tgt_pad_mask[:, 0, :].bool()
        tgt_pad_mask_full = tgt_pad_mask_full[:, None, :]  # (B, 1, MAX_T)
        attn_mask = future_mask & ~tgt_pad_mask_full  # True = attend, False = pad

        return attn_mask.unsqueeze(1)  # (B, 1, seq_len, MAX_T)

    def _update_causal_mask(self, attn_mask, image_locations, k_image_locations=None):
        """Update attn_mask so that image tokens can attend to other image tokens.

        Args:
            attn_mask (Tensor): ``(B, 1, q_len, k_len)`` bool mask, True = attend.
            image_locations (Tensor): ``(B, q_len)`` bool, True = image token in
                the query sequence.
            k_image_locations (Tensor, optional): ``(B, k_loc_len)`` bool, True =
                image token in the key sequence.  ``k_loc_len`` must satisfy
                ``k_loc_len <= k_len``.  When ``None`` (the default), defaults to
                ``image_locations`` — the square-mask case used during training
                where query and key sequences are identical.

        Returns:
            Tensor: updated ``attn_mask`` with image-to-image positions forced to
                ``True``.
        """
        B, _, q_len, k_len = attn_mask.shape
        device = attn_mask.device

        if k_image_locations is None:
            k_image_locations = image_locations

        is_q_img = image_locations  # (B, q_len)
        is_k_img = k_image_locations  # (B, k_loc_len)
        k_loc_len = is_k_img.size(1)

        # (B, q_len, k_loc_len): True where both tokens are image tokens
        img_block = is_q_img.unsqueeze(2) & is_k_img.unsqueeze(1)

        # Place into a (B, 1, q_len, k_len) mask, padding the remaining key
        # positions (positions k_loc_len..k_len-1) with False.  This handles
        # the training case where k_len == MAX_T >= seq_len == k_loc_len.
        full_mask = torch.zeros((B, 1, q_len, k_len), dtype=torch.bool, device=device)
        full_mask[:, :, :, :k_loc_len] = img_block.unsqueeze(1)

        return attn_mask | full_mask

    def _chunk_attn_mask(self, chunk_size, current_step, tgt_pad_mask, prefix_len=None, use_sliding_window=True):
        """Create an absolute-position attention mask for a prefill chunk.

        Handles positional/causal masking only.  Image-token type masking is
        applied separately via ``_update_causal_mask`` in ``_forward_eager``.

        Used for all chunks during prefill when a KV cache is present (both
        ``current_step == 0`` for the first chunk and ``current_step > 0`` for
        subsequent ones).  Building the mask with explicit absolute positions
        ensures the key dimension always equals ``cache_len_tgt`` regardless of
        chunk size, and avoids device-to-host syncs that would arise from
        comparing a 0-d CUDA ``current_step`` tensor to a Python scalar.

        Args:
            chunk_size (int): number of query tokens in this chunk.
            current_step (int or Tensor): absolute position of the first query
                token.  A 0-d scalar tensor (``self.cache_seqlens[0]``) or a
                plain Python ``int`` are both accepted; all arithmetic remains
                on-device to avoid unnecessary host synchronisation.
            tgt_pad_mask (Tensor): target padding mask ``(B, 1, chunk_size)``,
                True = padding token.
            prefix_len (Tensor, optional): ``(B,)`` int tensor with per-batch
                prefix lengths.  When provided and ``self.LM_type == "prefix"``
                prefix tokens are allowed to attend bidirectionally to every
                other prefix token, mirroring the logic of
                ``_causal_attn_mask``.
            use_sliding_window (bool): Whether to apply the sliding window
                constraint.  Pass ``False`` to get a full causal mask (used
                for full_attention layers in hybrid models like Gemma4).

        Returns:
            Tensor: boolean mask ``(B, 1, chunk_size, cache_len_tgt)``,
                True = position can be attended to.
        """
        B = tgt_pad_mask.size(0)
        device = tgt_pad_mask.device
        cache_len = self.cache_len_tgt

        # Absolute positions of each query token: shape (chunk_size, 1)
        q_pos = (current_step + torch.arange(chunk_size, device=device)).view(-1, 1)
        # Absolute positions of each cached key: shape (1, cache_len)
        k_pos = torch.arange(cache_len, device=device).view(1, -1)

        # Causal constraint: key position must not exceed query position
        mask = k_pos <= q_pos  # (chunk_size, cache_len)

        if use_sliding_window and self.sliding_window > 0:
            # Sliding window: key position must be within the window.
            # Use "- sliding_window + 1" to match the single-step decoding path
            # (start = current_step - sliding_window + 1), giving a window of
            # exactly sliding_window tokens (not sliding_window + 1).
            window_start = q_pos - self.sliding_window + 1
            mask = mask & (k_pos >= window_start)

        # Apply prefix-LM mask: prefix tokens attend to each other
        # bidirectionally regardless of the causal / sliding-window constraint.
        if self.LM_type == "prefix" and prefix_len is not None:
            plen = prefix_len.view(B, 1, 1)  # (B, 1, 1)
            # q_pos: (chunk_size, 1) -> (1, chunk_size, 1) for broadcasting
            # k_pos: (1, cache_len)  -> (1, 1, cache_len) for broadcasting
            q_in_prefix = q_pos.view(1, chunk_size, 1) < plen  # (B, chunk_size, 1)
            k_in_prefix = k_pos.view(1, 1, cache_len) < plen  # (B, 1, cache_len)
            # Guard: only allow the prefix bidirectional bonus for key positions
            # that have already been written to the KV cache by this chunk.
            # Positions k >= current_step + chunk_size are uninitialized and
            # must remain blocked, even if they fall inside the prefix.
            # Shape: (1, cache_len) — broadcasts over the (B, chunk_size) dims.
            filled_k = k_pos < (current_step + chunk_size)  # (1, cache_len)
            # (chunk_size, cache_len) | (B, chunk_size, cache_len) = (B, chunk_size, cache_len)
            mask = mask.unsqueeze(0) | (q_in_prefix & k_in_prefix & filled_k)
        else:
            mask = mask.unsqueeze(0)  # (1, chunk_size, cache_len) for broadcast below

        # Apply the left-padding mask stored from _init_cache:
        # left_pad_attn_mask[b, j] is True when position j is not a pad token.
        # left_pad_attn_mask unsqueeze(1) is (B, 1, cache_len);
        # broadcasts with mask (B or 1, chunk_size, cache_len).
        mask = mask & self.left_pad_attn_mask[:, :cache_len].unsqueeze(1)
        # mask is now (B, chunk_size, cache_len)

        return mask.unsqueeze(1)  # (B, 1, chunk_size, cache_len)
