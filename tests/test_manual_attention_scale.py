"""fp16 manual attention must scale the query before Q·Kᵀ."""

import unittest
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from eole.config.models import TransformerDecoderConfig
from eole.constants import PositionEncodingType
from eole.modules.attention.multi_headed_attn import SelfMHA
from eole.modules.attention.relative_position_bias import gen_relative_positions, relative_matmul


def _attention(attn_scaling, relative):
    config = TransformerDecoderConfig(
        hidden_size=64,
        heads=1,
        transformer_ff=64,
        attn_scaling=attn_scaling,
        position_encoding_type=(
            PositionEncodingType.Relative if relative else PositionEncodingType.SinusoidalInterleaved
        ),
        n_positions=4 if relative else None,
    )
    attention = SelfMHA(config, is_decoder=True).eval()
    nn.init.eye_(attention.final_linear.weight)
    if relative:
        nn.init.normal_(attention.relative_positions_embeddings.weight, std=0.1)
    return attention


class TestManualAttentionScale(unittest.TestCase):
    def test_fp16_scores_stay_finite_when_the_raw_product_overflows(self):
        dim = 64
        query = torch.full((1, 1, 1, dim), 70.0)
        key = torch.zeros((1, 2, 1, dim))
        key[:, 0] = 35
        key[:, 1] = 20
        value = torch.zeros((1, 2, 1, dim))
        value[:, 0] = 1
        value[:, 1] = -1
        raw = torch.matmul(query.half().transpose(1, 2), key.half().transpose(1, 2).transpose(2, 3))
        self.assertTrue(torch.isinf(raw).any())

        for attn_scaling in (None, 16.0):
            with self.subTest(attn_scaling=attn_scaling):
                attention = _attention(attn_scaling, relative=False)
                reference, _ = attention._compute_attention(key, value, query)
                half = attention.half()
                got, _ = half._compute_attention(key.half(), value.half(), query.half())

                self.assertTrue(torch.isfinite(got).all())
                torch.testing.assert_close(got.float(), reference, atol=1e-2, rtol=1e-2)

    def test_grouped_attention_softcaps_scaled_logits_before_masking(self):
        config = TransformerDecoderConfig(
            hidden_size=8, heads=2, heads_kv=1, transformer_ff=16, attention_softcap=2.0, attn_scaling=4.0
        )
        attention = SelfMHA(config).eval()
        nn.init.eye_(attention.final_linear.weight)
        query = torch.ones(1, 1, 2, 4)
        key = torch.tensor([4.0, 0.0, 8.0]).view(1, 3, 1, 1).expand(-1, -1, -1, 4)
        mask = torch.tensor([[[[True, True, False]]]])
        output, weights = attention._compute_attention(key, key, query, attn_mask=mask, return_attn=True)
        scores = 2 * torch.tanh(torch.tensor([8.0, 0.0, 16.0]) / 2)
        expected = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        torch.testing.assert_close(weights, expected.expand_as(weights))
        torch.testing.assert_close(output, (4 * expected[..., 0]).expand_as(output))

    @pytest.mark.gpu
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_cuda_softcap_routes_around_sdpa_and_reaches_flash_cache(self):
        config = TransformerDecoderConfig(
            hidden_size=128, heads=2, heads_kv=1, head_dim=64, transformer_ff=256, attention_softcap=2.0
        )
        attention = SelfMHA(config).cuda().half().eval()
        for parameter in attention.parameters():
            nn.init.normal_(parameter, std=0.05)
        hidden = torch.randn(1, 1, 128, device="cuda", dtype=torch.float16)
        with patch("eole.modules.attention.multi_headed_attn._sdpa", side_effect=AssertionError("uncapped SDPA")):
            attention(hidden)
        attention.kcache = hidden.new_zeros(1, 8, 1, 64)
        attention.vcache = torch.zeros_like(attention.kcache)
        with patch.object(
            attention, "flash_attn_with_kvcache", create=True, return_value=hidden.view(1, 1, 2, 64)
        ) as flash:
            attention(hidden, cache_seqlens=torch.zeros(1, device="cuda", dtype=torch.int32))
            self.assertEqual(flash.call_args.kwargs["softcap"], 2.0)

    def test_softcapped_generator_keeps_embedding_tie(self):
        from eole.config.models import TransformerLMModelConfig
        from eole.models.model import DecoderModel

        config = TransformerLMModelConfig(
            hidden_size=8,
            heads=2,
            layers=1,
            transformer_ff=16,
            embeddings={"tgt_word_vec_size": 8},
            decoder={"final_logit_softcap": 3.0},
            share_decoder_embeddings=True,
            generator_bias=True,
        )
        vocabs = {"tgt": {"<pad>": 0, "a": 1}, "specials": {"pad_token": "<pad>"}}
        model = DecoderModel.build_blocks(config, vocabs)
        model.build_generator(config, None, vocabs)
        self.assertIs(model.generator.weight, model.tgt_emb.embeddings.weight)
        nn.init.ones_(model.generator.weight)
        nn.init.constant_(model.generator.bias, -6.0)
        logits = model.generator(torch.ones(1, 8))
        torch.testing.assert_close(logits, 3 * torch.tanh(torch.full_like(logits, 2.0) / 3))

    def test_relative_term_keeps_the_unscaled_query(self):
        torch.manual_seed(0)
        attention = _attention(attn_scaling=None, relative=True)
        dim = attention.dim_per_head
        query = torch.randn(1, 3, 1, dim)
        key = torch.randn(1, 3, 1, dim)
        value = torch.randn(1, 3, 1, dim)
        _, got = attention._compute_attention(key, value, query, return_attn=True)

        scale = dim**-0.5
        query_heads = query.transpose(1, 2)
        scores = torch.matmul(query_heads * scale, key.transpose(1, 2).transpose(2, 3))
        matrix = gen_relative_positions(key.size(1), attention.n_positions)
        relations = attention.relative_positions_embeddings(matrix)
        scores = scores + relative_matmul(query_heads, relations, True)
        expected = F.softmax(scores.float(), dim=-1)

        torch.testing.assert_close(got.float(), expected)
