"""Decoder KV caches must accommodate the heads projected on each rank."""

import unittest

import torch

from eole.config.inference import InferenceConfig
from eole.config.models import TransformerDecoderConfig
from eole.decoders.transformer import TransformerDecoder


class TestDecoderKVCache(unittest.TestCase):
    def test_cache_accepts_local_prefill_and_decode_keys(self):
        for heads_kv in (None, 2):
            for parallel_mode, world_size in (("data_parallel", 2), ("tensor_parallel", 1), ("tensor_parallel", 2)):
                for dynamic_shapes in (True, False):
                    with self.subTest(heads_kv=heads_kv, mode=parallel_mode, ranks=world_size, dynamic=dynamic_shapes):
                        config = TransformerDecoderConfig(
                            layers=1,
                            hidden_size=64,
                            heads=4,
                            heads_kv=heads_kv,
                            transformer_ff=128,
                            with_cross_attn=False,
                            max_position_embeddings=8,
                        )
                        running = InferenceConfig(
                            parallel_mode=parallel_mode,
                            world_size=world_size,
                            self_attn_backend="pytorch",
                            dynamic_shapes=dynamic_shapes,
                        )
                        decoder = TransformerDecoder(config, running_config=running).eval()
                        # These tests construct modules without loading a checkpoint.
                        with torch.no_grad():
                            for parameter in decoder.parameters():
                                parameter.fill_(0.01)
                        inputs = torch.randn(2, 3, 64)
                        decoder._init_cache(inputs, torch.zeros(2, 1, 3, dtype=torch.bool))
                        attention = decoder.transformer_layers[0].self_attn
                        key, value, query = attention._prepare_inputs(inputs, inputs, inputs)
                        local_heads = (heads_kv or 4) // running.parallel_gpu
                        capacity = 3 if dynamic_shapes else 8
                        self.assertEqual(attention.kcache.shape, (2, capacity, local_heads, 16))
                        self.assertEqual(attention.vcache.shape, attention.kcache.shape)
                        attention._update_cache_w_inputs(query, key, value, decoder.cache_seqlens, torch.arange(3))
                        torch.testing.assert_close(attention.kcache[:, :3], key)
                        torch.testing.assert_close(attention.vcache[:, :3], value)

                        decoder.cache_seqlens.fill_(3)
                        decoder._extend_cache(addzeros=2)
                        self.assertEqual(attention.kcache.shape[2], local_heads)
                        # Extension must preserve the populated prefix.
                        torch.testing.assert_close(attention.kcache[:, :3], key)
                        token = torch.randn(2, 1, 64)
                        next_key, next_value, next_query = attention._prepare_inputs(token, token, token)
                        attention._update_cache_w_inputs(
                            next_query, next_key, next_value, decoder.cache_seqlens, torch.tensor([3])
                        )
                        torch.testing.assert_close(attention.kcache[:, 3:4], next_key)
                        torch.testing.assert_close(attention.vcache[:, 3:4], next_value)

    def test_single_token_flash_prefill_fits_the_query_group(self):
        from unittest.mock import patch

        decoder = TransformerDecoder(
            TransformerDecoderConfig(layers=1, hidden_size=32, heads=4, heads_kv=2, transformer_ff=64),
            running_config=InferenceConfig(dynamic_shapes=True),
        ).eval()
        # Exercise the cache geometry on CPU without invoking a CUDA kernel.
        for flash, expected in [(True, 2), (False, 1)]:
            with patch.object(decoder, "_can_use_flash_cache", return_value=flash):
                decoder._init_cache(torch.zeros(2, 1, 32), torch.zeros(2, 1, 1, dtype=torch.bool))
            self.assertEqual(decoder.transformer_layers[0].self_attn.kcache.shape, (2, expected, 2, 8))
            self.assertEqual(decoder.left_pad_attn_mask.shape, (2, expected))
            self.assertEqual(decoder.cache_seqlens.tolist(), [0, 0])

    @torch.inference_mode()
    def test_cross_attention_has_its_own_heads_and_normalizes_cached_projections(self):
        config = TransformerDecoderConfig(
            layers=1,
            hidden_size=32,
            heads=4,
            head_dim=8,
            heads_kv=2,
            cross_attn_heads_kv=4,
            transformer_ff=64,
            with_cross_attn=True,
            query_norm=True,
            key_norm=True,
        )
        decoder = TransformerDecoder(config, running_config=InferenceConfig(self_attn_backend="pytorch")).eval()
        layer = decoder.transformer_layers[0]
        attention = layer.context_attn
        generator = torch.Generator().manual_seed(13)
        for param in attention.parameters():
            param.normal_(std=0.1, generator=generator)
        memory = torch.randn(2, 7, 32, generator=generator)
        query = torch.randn(2, 3, 32, generator=generator)
        mask = (torch.arange(7) < torch.tensor([[5], [7]]))[:, None, None, :]
        expected, _ = attention(memory, memory, query, attn_mask=mask)
        decoder._init_cache(query, torch.zeros(2, 1, 3, dtype=torch.bool), enc_out=memory)
        self.assertEqual(layer.self_attn.kcache.shape[2], 2)
        self.assertEqual(attention.kcache.shape, (2, 7, 4, 8))
        actual, _ = attention(memory, memory, query, attn_mask=mask)
        torch.testing.assert_close(actual, expected)

    def test_reinitialization_reuses_and_clears_compatible_cache(self):
        decoder = TransformerDecoder(
            TransformerDecoderConfig(
                layers=1,
                hidden_size=64,
                heads=4,
                heads_kv=2,
                transformer_ff=128,
                with_cross_attn=False,
                max_position_embeddings=8,
            ),
            running_config=InferenceConfig(self_attn_backend="pytorch"),
        ).eval()
        attention = decoder.transformer_layers[0].self_attn
        inputs = torch.randn(1, 3, 64)
        mask = torch.zeros(1, 1, 3, dtype=torch.bool)
        decoder._init_cache(inputs, mask)
        old = (attention.kcache, attention.vcache)
        for cache in old:
            cache.fill_(42)
        decoder.cache_seqlens.fill_(3)
        decoder._init_cache(inputs, mask)
        self.assertIs(attention.kcache, old[0])
        self.assertIs(attention.vcache, old[1])
        self.assertEqual(attention.kcache.count_nonzero().item(), 0)
        self.assertEqual(attention.vcache.count_nonzero().item(), 0)
        self.assertEqual(decoder.cache_seqlens.item(), 0)
        decoder._init_cache(inputs.expand(2, -1, -1), mask.expand(2, -1, -1))
        self.assertIsNot(attention.kcache, old[0])
        self.assertEqual(attention.kcache.shape[0], 2)
        old = attention.kcache
        decoder._init_cache(inputs.double(), mask)
        self.assertIsNot(attention.kcache, old)
        self.assertEqual(attention.kcache.dtype, torch.float64)

    def test_single_path_tiling_does_not_duplicate_cache(self):
        from types import SimpleNamespace
        from eole.predict.decode_strategy import DecodeStrategy

        state = torch.randn(1, 8, 2, 16)
        for paths in (1, 2):
            strategy = SimpleNamespace(beam_size=paths)
            tile_fn, _, _ = DecodeStrategy.initialize_tile(strategy, None, torch.tensor([3]))
            result = tile_fn(state)
            if paths == 1:
                self.assertIs(result, state)
            else:
                self.assertEqual(result.shape[0], 2)
                torch.testing.assert_close(result, state.repeat_interleave(2, dim=0))
