import unittest
from types import SimpleNamespace

import pytest
import torch

from eole.config.models import TransformerDecoderConfig
from eole.config.run import PredictConfig
from eole.decoders.transformer import TransformerDecoder
from eole.modules.moe.block_float_experts import BlockFloatExperts, BlockFloatExpertWeight
from eole.modules.looped.looped_transformer import SoftcappedLinear


def _expert_weight(tensors, shape):
    nvfp4 = "w_amax" in tensors
    layer = BlockFloatExpertWeight(shape, "nvfp4" if nvfp4 else "mxfp8").to(tensors["w"].device)
    layer.weight = tensors["w"]
    layer.scales = tensors["w_scale"]
    if nvfp4:
        layer.amax = tensors["w_amax"]
        layer.scale_denominator = tensors["w_outer_scale_denominator"]
    layer.prepare()
    return layer


def _tiny_decoder(
    device="cpu", dtype=torch.float32, *, packed=False, attention_backend="default", expert_backend="weight_only"
):
    cfg = TransformerDecoderConfig(
        hidden_size=32,
        layers=4,
        heads=2,
        heads_kv=1,
        head_dim=16,
        sliding_window=3,
        layer_norm="rms",
        norm_eps=1e-6,
        num_experts=3,
        num_experts_per_tok=2,
        moe_transformer_ff=16,
        layer_types=["sliding_attention", "full_attention"] * 2,
        layer_loop=dict(
            core_start=1,
            core_end=3,
            passes=3,
            gate_rank=8,
            residual_block_size=1,
            convolution_width=3,
            relative_dim=4,
            relative_extent=3,
            query_clip=4,
            relative_clip=4,
            log_scale_floor=4,
            log_scale_alpha=0.1,
            expert_formats=["nvfp4"] * 4,
            route_scale=1,
            gate_softcap=4,
            up_softcap=25,
            logit_softcap=30,
            output_vocab_size=21,
        ),
    )
    running = PredictConfig(
        model_path=["dummy"],
        src="dummy",
        beam_size=1,
        batch_size=1,
        context_length=12,
        prefill_chunk_size=2,
        relative_attention_backend=attention_backend,
        block_float_expert_backend=expert_backend,
    )
    decoder = TransformerDecoder(cfg, running).to(device).eval()
    generator = SoftcappedLinear(32, 24, 21, 30, device=device).to(dtype)
    rng = torch.Generator(device=device).manual_seed(7)

    for parameter in decoder.parameters():
        parameter.data = (torch.randn(parameter.shape, device=device, generator=rng) * 0.2).to(dtype)
    for buffer in decoder.buffers():
        if buffer.dtype == torch.uint8:
            buffer.random_(0, 256, generator=rng)
        elif buffer.dtype == torch.float8_e4m3fn:
            buffer.copy_(torch.full(buffer.shape, 0.125, device=device))
        else:
            buffer.fill_(0.9)
    decoder._decode_graph_enabled = packed
    decoder.prepare_looped_inference(running)
    hidden = torch.randn((1, 10, 32), device=device, dtype=dtype, generator=rng)
    return decoder, generator, hidden


def _decode(decoder, hidden, *, step=0):
    pad = torch.zeros((1, 1, hidden.size(1)), device=hidden.device, dtype=torch.bool)
    return decoder(hidden.contiguous(), step=step, tgt_pad_mask=pad)[0]


class TestLoopedDecoder(unittest.TestCase):
    def test_recipe_preserves_fixture_roles_and_generation_spans(self):
        from recipes.inkling2.predict import render_messages, render_prompt

        template = (
            "{{ reasoning_effort }}|{% generation %}"
            "{% for message in messages %}{{ message.role }}:{{ message.content }}|{% endfor %}"
            "{% endgeneration %}"
        )
        messages = [
            {"role": "system", "content": "Return the story alone."},
            {"role": "user", "content": "第一章\nKeep {braces}."},
        ]
        self.assertEqual(
            render_messages(template, messages, "none"),
            "none|system:Return the story alone.|user:第一章\nKeep {braces}.|",
        )
        self.assertEqual(render_prompt(template, "Hello", "low"), "low|user:Hello|")

    @torch.inference_mode()
    def test_dspark_feature_mix_rounds_after_normalization(self):
        from eole.modules.speculation.dspark import DSparkDrafter

        torch.manual_seed(11)
        config = SimpleNamespace(
            hidden_size=16,
            markov_rank=4,
            intermediate_size=32,
            layers=3,
            target_visits=[0, 1, 2, 3],
            block_size=8,
            norm_eps=1e-6,
            heads=2,
            kv_heads=1,
            head_dim=8,
            rope_theta=1000000,
            local_layers=[0, 2],
            sliding_window=8,
        )
        draft = DSparkDrafter(config, 24).to(torch.bfloat16)
        for parameter in draft.parameters():
            parameter.normal_(0, 0.2)
        draft.register_buffer("mix_weights", draft.fuse_weight.float().softmax(-1))
        features = torch.randn(1, 5, 64).to(torch.bfloat16)
        mixed = (features.unflatten(-1, (4, 16)).float() * draft.mix_weights[-1, :, None]).sum(-2)
        norm = draft.markov_head.dflare_norm
        expected = torch.nn.functional.rms_norm(
            mixed[:, -1:],
            (16,),
            norm.weight.float(),
            norm.eps,
        ).to(features.dtype)
        draft.set_context(features, 0)
        torch.testing.assert_close(draft.last_feature, expected, rtol=0, atol=0)
        # Context projections must also receive the FP32-normalized mix rounded
        # once, rather than an already-rounded weighted sum.
        for i, layer in enumerate(draft.layers):
            mixed = (features.unflatten(-1, (4, 16)).float() * draft.mix_weights[i, :, None]).sum(-2)
            norm = layer.dflare_norm
            context = torch.nn.functional.rms_norm(mixed, (16,), norm.weight.float(), norm.eps).to(features.dtype)
            positions = torch.arange(5)
            expected_kv = layer.self_attn.context_kv(context, draft._rope(positions, features.device))
            for actual, reference in zip(draft.cache[i], expected_kv):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_expert_dequantization(self):
        fp4 = {
            "w": torch.tensor([[[0x21] * 8], [[0x97] * 8]], dtype=torch.uint8),
            "w_scale": torch.tensor([[[2]], [[1]]], dtype=torch.float8_e4m3fn),
            "w_amax": torch.tensor([1.0, 4.0]),
            "w_outer_scale_denominator": torch.tensor([2.0]),
        }
        layer = _expert_weight(fp4, (2, 1, 16))
        weights = layer(torch.tensor([1, 0]), torch.bfloat16)
        expected = torch.tensor([[[12.0, -1] * 8], [[0.5, 1.0] * 8]], dtype=torch.bfloat16)
        torch.testing.assert_close(weights, expected)

        fp8 = {
            "w": torch.full((2, 1, 32), -2, dtype=torch.float32).to(torch.float8_e4m3fn),
            "w_scale": torch.tensor([[[126]], [[128]]], dtype=torch.uint8),
        }
        layer = _expert_weight(fp8, (2, 1, 32))
        torch.testing.assert_close(layer(0, torch.float32), torch.full((1, 32), -1.0))
        torch.testing.assert_close(layer(1, torch.float32), torch.full((1, 32), -4.0))

    @torch.inference_mode()
    def test_chunked_prefill_matches_full_forward_across_window(self):
        decoder, generator, hidden = _tiny_decoder()
        hidden = hidden[:, :7].contiguous()
        expected = generator(_decode(decoder, hidden))
        pad = torch.zeros((1, 1, hidden.size(1)), dtype=torch.bool)
        decoder._init_cache(hidden, pad)
        actual = generator(_decode(decoder, hidden))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        assert decoder.cache_seqlens.item() == hidden.size(1)
        assert [state.key.size(-2) for state in decoder._visit_caches] == [2, 7] * 4
        assert len({state.conv["k"].data_ptr() for state in decoder._visit_caches}) == 8
        assert torch.isneginf(actual[..., 21:]).all()

    @torch.inference_mode()
    def test_verify_commit_matches_direct_decode_across_window(self):
        decoder, _, hidden = _tiny_decoder()
        prefix, proposals = hidden[:, :6].contiguous(), hidden[:, 6:9].contiguous()
        for accepted in (0, 1, 2, 3):
            with self.subTest(committed_inputs=accepted):
                decoder._init_cache(prefix, torch.zeros((1, 1, 6), dtype=torch.bool))
                _decode(decoder, prefix)
                decoder.begin_loop_verification()
                _decode(decoder, proposals, step=6)
                decoder.finish_loop_verification(accepted)
                actual = _decode(decoder, hidden[:, 9:], step=6 + accepted)
                decoder._init_cache(prefix, torch.zeros((1, 1, 6), dtype=torch.bool))
                _decode(decoder, prefix)
                for i in range(accepted):
                    _decode(decoder, proposals[:, i : i + 1], step=6 + i)
                expected = _decode(decoder, hidden[:, 9:], step=6 + accepted)
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_vision_preprocessing_pads_rectangular_images(self):
        from PIL import Image

        from eole.inputters.image_utils import process_image

        image = Image.new("RGB", (41, 21), (255, 0, 0))
        result = process_image(image, adapter="inkling2", image_patch_size=40)
        self.assertEqual(result["tokens"], "<|unused_200054|>" * 2)
        pixels = torch.from_numpy(result["image"])
        self.assertEqual(tuple(pixels.shape), (3, 40, 80))
        torch.testing.assert_close(pixels[:, 20, 40], torch.tensor([1.0, -1.0, -1.0]))
        torch.testing.assert_close(pixels[:, 21, 40], torch.full((3,), -1.0 - 1 / 127.5))

    def test_vision_preprocessing_rejects_oversized_images(self):
        from PIL import Image

        from eole.inputters.image_utils import INKLING2_MAX_PATCHES, process_image

        side = int(INKLING2_MAX_PATCHES**0.5)
        image = Image.new("RGB", (side * 4, side * 4), (0, 0, 0))
        process_image(image, adapter="inkling2", image_patch_size=4)
        with self.assertRaisesRegex(ValueError, "above the 4096-patch budget"):
            process_image(image, adapter="inkling2", image_patch_size=2)

    def test_spatial_merge_projector_grid_shapes(self):
        from eole.adapters.adapters import SpatialMergeProjector

        config = SimpleNamespace(
            encoder=SimpleNamespace(patch_size=2, hidden_size=8, projector_hidden_size=6),
            decoder=SimpleNamespace(hidden_size=5),
            spatial_merge_size=2,
        )
        projector = SpatialMergeProjector(config)

        # (32, 32) and (16, 48) pixels are 16x16 and 8x24 patches: both divide by 2.
        tokens = torch.randn(1, 16 * 16 + 8 * 24 + 2, 8)
        output = projector(tokens, [(32, 32), (16, 48)])
        self.assertEqual(tuple(output.shape), (1, (16 * 16 + 8 * 24) // 4, 5))

        ragged = torch.randn(1, 6 * 5 + 1, 8)
        with self.assertRaisesRegex(ValueError, "divisible by spatial_merge_size=2"):
            projector(ragged, [(12, 10)])


@pytest.mark.gpu
@pytest.mark.gpu_optional
@unittest.skipUnless(
    torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
    "requires NVIDIA SM89 or newer",
)
class TestLoopedDecoderCUDA(unittest.TestCase):
    @torch.inference_mode()
    def test_cuda_graph_matches_eager_across_ring_wrap(self):
        for prefix_length in (2, 5):
            with self.subTest(prefix_length=prefix_length):
                decoder, generator, hidden = _tiny_decoder("cuda", torch.bfloat16, packed=True)
                pad = torch.zeros((1, 1, prefix_length), device="cuda", dtype=torch.bool)
                prefix = hidden[:, :prefix_length].contiguous()
                decoder._init_cache(prefix, pad)
                _decode(decoder, prefix)
                expected = [
                    generator(_decode(decoder, token, step=i))[..., :21]
                    for i, token in enumerate(hidden[:, prefix_length:].split(1, dim=1), prefix_length)
                ]

                for _ in range(2):
                    decoder._disable_cache()
                    decoder._init_cache(prefix, pad)
                    decoder._loop_cache_capacity = hidden.size(1)
                    decoder._decode_graph_request_allowed = True
                    _decode(decoder, prefix)
                    for i, token in enumerate(hidden[:, prefix_length:].split(1, dim=1), prefix_length):
                        actual = generator(_decode(decoder, token, step=i))[..., :21]
                        assert decoder.cache_seqlens.item() == i + 1
                        divergence = torch.nn.functional.kl_div(
                            actual.log_softmax(-1),
                            expected[i - prefix_length].log_softmax(-1),
                            reduction="sum",
                            log_target=True,
                        )
                        assert divergence.item() < 5e-4
                    assert decoder._decode_graph.graph is not None

    @pytest.mark.gpu
    @pytest.mark.gpu_optional
    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12,
        "fused relative decode requires Blackwell",
    )
    @torch.inference_mode()
    def test_default_fused_graph_matches_reference_across_ring_wrap(self):
        # Exercise the configured default, including fused convolution/cache writes,
        # rather than only testing the standalone attention kernel.
        self.assertEqual(PredictConfig(model_path=["dummy"], src="dummy").relative_attention_backend, "fused")
        reference, head, hidden = _tiny_decoder("cuda", torch.bfloat16, packed=True)
        fused, _, _ = _tiny_decoder("cuda", torch.bfloat16, packed=True, attention_backend="fused")
        self.assertTrue(
            all(layer.block_residual.attention.fused_attention_decode for layer in fused.transformer_layers)
        )
        prefix = hidden[:, :5].contiguous()
        outputs = []
        for decoder in (reference, fused):
            decoder._init_cache(prefix, torch.zeros((1, 1, 5), device="cuda", dtype=torch.bool))
            decoder._loop_cache_capacity = hidden.size(1)
            decoder._decode_graph_request_allowed = True
            _decode(decoder, prefix)
            outputs.append(
                torch.cat(
                    [
                        head(_decode(decoder, token, step=i))[..., :21]
                        for i, token in enumerate(hidden[:, 5:].split(1, dim=1), 5)
                    ],
                    dim=1,
                )
            )
            self.assertIsNotNone(decoder._decode_graph.graph)
        # Split attention retains FP32 probabilities until its value reduction;
        # compare distributions rather than promising bit-identical BF16 logits.
        divergence = torch.nn.functional.kl_div(
            outputs[1].log_softmax(-1),
            outputs[0].log_softmax(-1),
            reduction="batchmean",
            log_target=True,
        ) / outputs[0].size(1)
        self.assertLess(divergence.item(), 5e-4)

    @torch.inference_mode()
    def test_decode_dense_dispatch_matches_reference(self):
        from eole.modules.looped.decode_kernels import EoleDecodeKernels

        rng = torch.Generator(device="cuda").manual_seed(37)
        kernels = EoleDecodeKernels()
        # The <=4-row dot-product and 8/16-row tiled paths must both be covered.
        # Width >=512 is required to reach the production dispatch.
        for width in (512, 2048):
            weight = torch.randn((128, width), device="cuda", dtype=torch.bfloat16, generator=rng)
            for rows in (1, 2, 3, 4, 8, 16):
                for dtype in (torch.bfloat16, torch.float32):
                    with self.subTest(width=width, rows=rows, output_dtype=dtype):
                        x = torch.randn((1, rows, width), device="cuda", dtype=torch.bfloat16, generator=rng)
                        actual = kernels.linear(x, weight, out_dtype=dtype)
                        expected = torch.nn.functional.linear(x.float(), weight.float()).to(dtype)
                        torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.008)

    @torch.inference_mode()
    def test_verifier_graph_replays_across_partial_commits(self):
        for width in (3, 4, 8):
            with self.subTest(verify_width=width):
                self._check_verifier_graph_commits(width)

    @pytest.mark.gpu
    @pytest.mark.gpu_optional
    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12,
        "native FP4 requires SM120/121",
    )
    @torch.inference_mode()
    def test_native_fp4_verifier_graph_replays_across_partial_commits(self):
        for width in (4, 8):
            with self.subTest(verify_width=width):
                self._check_verifier_graph_commits(width, expert_backend="native_fp4")

    def _check_verifier_graph_commits(self, verify_width, *, expert_backend="weight_only"):
        from eole.ops import _CPP_OPS_AVAILABLE

        if not _CPP_OPS_AVAILABLE:
            self.skipTest("requires Eole MoE routing extension")
        prefix_length = 5
        # Width 3 retains the independent PyTorch-reference comparison.
        # Production widths additionally isolate graph replay/commit correctness
        # from BF16 differences between packed and dequantized expert kernels.
        eager, _, _ = _tiny_decoder("cuda", torch.bfloat16, packed=verify_width != 3, expert_backend=expert_backend)
        packed, head, hidden = _tiny_decoder("cuda", torch.bfloat16, packed=True, expert_backend=expert_backend)
        hidden = hidden.repeat(1, 6, 1)
        prefix = hidden[:, :prefix_length].contiguous()
        for decoder in (eager, packed):
            decoder._loop_cache_capacity = hidden.size(1)
            decoder._dspark_visits = (1, 3)
            decoder._init_cache(
                prefix,
                torch.zeros((1, 1, prefix_length), device="cuda", dtype=torch.bool),
            )
            _decode(decoder, prefix)
        if verify_width != 3:
            eager._fix_loop_caches(verify_width)
            eager._verify_graph_sequence_length = 0  # Same kernels without graph replay.
        packed._verify_graph_request_allowed = True
        packed._verify_graph_sequence_length = verify_width
        start = prefix_length
        capture = None
        for cycle, (width, committed) in enumerate(
            (
                (verify_width, 1),
                (verify_width, 2),
                (verify_width, 0),
                (verify_width - 1, 1),
                (verify_width, verify_width),
                (verify_width, 2),
            )
        ):
            block = hidden[:, start : start + width].contiguous()
            mask = torch.zeros((1, 1, width), device="cuda", dtype=torch.bool)
            outputs = []
            for decoder in (eager, packed):
                decoder.begin_loop_verification()
                decoder._speculative_forward = True
                output, attn = decoder(block, step=start, tgt_pad_mask=mask)
                decoder._speculative_forward = False
                decoder.finish_loop_verification(committed)
                self.assertEqual(decoder.cache_seqlens.item(), start + committed)
                outputs.append(head(output)[..., :21])
                self.assertEqual(attn["dspark_features"].shape, (1, width, 96))
            tolerance = 0.04 if verify_width == 3 else 1e-4
            torch.testing.assert_close(
                outputs[0],
                outputs[1],
                atol=tolerance,
                rtol=tolerance,
                msg=lambda message: f"cycle={cycle}, width={width}, committed={committed}\n{message}",
            )
            if cycle == 2:
                capture = packed._verify_graph.graph
                self.assertIsNotNone(capture)
            elif cycle > 2:
                self.assertIs(packed._verify_graph.graph, capture)
            start += committed

    @torch.inference_mode()
    def test_cuda_expert_gemv_matches_dequantized_reference(self):
        for nvfp4 in (True, False):
            with self.subTest(nvfp4=nvfp4):
                from eole.triton.block_float_moe import expert_gemv

                if nvfp4:
                    tensors = {
                        "w": torch.randint(0, 256, (3, 7, 48), dtype=torch.uint8, device="cuda"),
                        "w_scale": torch.rand(3, 7, 6, device="cuda").to(torch.float8_e4m3fn),
                        "w_amax": torch.tensor([1.0, 2.0, 3.0], device="cuda"),
                        "w_outer_scale_denominator": torch.tensor([2.0], device="cuda"),
                    }
                else:
                    tensors = {
                        "w": torch.randn(3, 7, 96, device="cuda").to(torch.float8_e4m3fn),
                        "w_scale": torch.randint(125, 129, (3, 7, 3), dtype=torch.uint8, device="cuda"),
                    }
                layer = _expert_weight(tensors, (3, 7, 96))
                selected = torch.tensor([2, 0], device="cuda")
                vectors = torch.randn(2, 96, device="cuda", dtype=torch.bfloat16)
                for shared_input in (False, True):
                    x = vectors[:1] if shared_input else vectors
                    expected = (layer(selected, x.dtype) @ x.unsqueeze(-1)).squeeze(-1)
                    actual = expert_gemv(layer, x, selected, shared_input=shared_input)
                    torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.008)

    @torch.inference_mode()
    def test_cuda_decode_kernels_match_reference(self):
        from eole.triton.looped_decode import expert_down, expert_gate_up, fused_route, ll_gemm

        for nvfp4 in (True, False):
            with self.subTest(nvfp4=nvfp4):
                if nvfp4:
                    gate_tensors = {
                        "w": torch.randint(0, 256, (3, 128, 48), dtype=torch.uint8, device="cuda"),
                        "w_scale": torch.rand(3, 128, 6, device="cuda").to(torch.float8_e4m3fn),
                        "w_amax": torch.tensor([1.0, 2.0, 3.0], device="cuda"),
                        "w_outer_scale_denominator": torch.tensor([2.0], device="cuda"),
                    }
                    down_tensors = {
                        "w": torch.randint(0, 256, (3, 96, 32), dtype=torch.uint8, device="cuda"),
                        "w_scale": torch.rand(3, 96, 4, device="cuda").to(torch.float8_e4m3fn),
                        "w_amax": torch.tensor([1.0, 2.0, 3.0], device="cuda"),
                        "w_outer_scale_denominator": torch.tensor([2.0], device="cuda"),
                    }
                else:
                    gate_tensors = {
                        "w": torch.randn(3, 128, 96, device="cuda").to(torch.float8_e4m3fn),
                        "w_scale": torch.randint(125, 129, (3, 128, 3), dtype=torch.uint8, device="cuda"),
                    }
                    down_tensors = {
                        "w": torch.randn(3, 96, 64, device="cuda").to(torch.float8_e4m3fn),
                        "w_scale": torch.randint(125, 129, (3, 96, 2), dtype=torch.uint8, device="cuda"),
                    }
                gate_up = _expert_weight(gate_tensors, (3, 128, 96))
                down = _expert_weight(down_tensors, (3, 96, 64))
                x = torch.randn(1, 96, device="cuda", dtype=torch.bfloat16)
                selected = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
                gate_cap, up_cap = 4.0, 25.0

                activated = expert_gate_up(x, selected, gate_up, gate_cap, up_cap)
                expected_gate_up = gate_up(selected, x.dtype).float() @ x[0].float()
                gate, up = expected_gate_up.unflatten(-1, (-1, 2)).unbind(-1)
                expected_act = gate_cap * (gate / gate_cap).tanh() * gate.sigmoid() * up_cap * (up / up_cap).tanh()
                torch.testing.assert_close(activated.float(), expected_act, atol=0.03125, rtol=0.008)

                routes = expert_down(activated, selected, down)
                expected_routes = torch.stack(
                    [down(selected[r], x.dtype).float() @ activated[r].float() for r in range(2)]
                )
                torch.testing.assert_close(routes.float(), expected_routes, atol=0.03125, rtol=0.008)

                gate_weight = torch.randn(3, 96, device="cuda", dtype=torch.float32)
                correction = torch.randn(3, device="cuda", dtype=torch.float32) * 0.1
                weights, indices = fused_route(x, gate_weight, correction, 2, 8.0)
                scores = torch.nn.functional.linear(x.float(), gate_weight).sigmoid()
                expected_indices = (scores + correction).topk(2, sorted=False).indices[0]
                self.assertEqual(set(indices.tolist()), set(expected_indices.tolist()))
                expected_weights = scores[0].gather(0, expected_indices)
                expected_weights = expected_weights * (8.0 / (expected_weights.sum() + 1e-20))
                torch.testing.assert_close(
                    weights[torch.argsort(indices)],
                    expected_weights[torch.argsort(expected_indices)],
                    atol=1e-5,
                    rtol=1e-4,
                )

                proj = torch.randn(64, 96, device="cuda", dtype=torch.bfloat16)
                actual = ll_gemm(x, proj)
                expected = torch.nn.functional.linear(x, proj)
                torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.008)

    @torch.inference_mode()
    def test_grouped_experts_match_reference(self):
        from eole.ops import _CPP_OPS_AVAILABLE

        if not _CPP_OPS_AVAILABLE:
            self.skipTest("requires Eole MoE routing extension")
        config = SimpleNamespace(
            num_experts=5,
            hidden_size=96,
            moe_transformer_ff=96,
            layer_loop=SimpleNamespace(gate_softcap=4, up_softcap=25),
        )
        rng = torch.Generator(device="cuda").manual_seed(19)
        for weight_format in ("nvfp4", "mxfp8"):
            with self.subTest(weight_format=weight_format):
                experts = BlockFloatExperts(config, weight_format).cuda()
                for layer in (experts.gate_up, experts.down):
                    if layer.nvfp4:
                        layer.weight.random_(0, 256, generator=rng)
                        layer.scales.copy_(torch.rand(layer.scales.shape, device="cuda", generator=rng))
                        layer.amax.copy_(torch.arange(1, 6, device="cuda"))
                        layer.scale_denominator.fill_(16)
                    else:
                        layer.weight.copy_(torch.randn(layer.weight.shape, device="cuda", generator=rng))
                        layer.scales.random_(122, 125, generator=rng)
                experts.prepare()
                self.assertTrue(experts._grouped_prefill)
                for size in (7, 97):
                    with self.subTest(tokens=size):
                        inputs = torch.randn((size, 96), device="cuda", dtype=torch.bfloat16, generator=rng)
                        rows = torch.rand((size, 4), device="cuda", generator=rng)
                        weights, indices = rows.topk(2)
                        weights = weights / weights.sum(dim=-1, keepdim=True)
                        # Use FP32 accumulation so the reference does not depend on cuBLAS's BF16
                        # reduced-precision reductions. Round each projection back to BF16.
                        expected = torch.zeros_like(inputs, dtype=torch.float32)
                        for expert in range(4):
                            token, route = torch.where(indices == expert)
                            gate_up = torch.nn.functional.linear(
                                inputs[token].float(), experts.gate_up(expert, inputs.dtype).float()
                            ).to(inputs.dtype)
                            down = torch.nn.functional.linear(
                                experts._activate(gate_up).float(), experts.down(expert, inputs.dtype).float()
                            ).to(inputs.dtype)
                            expected.index_add_(0, token, down.float() * weights[token, route, None])
                        actual = experts(inputs, weights, indices).float()
                        expected = expected.to(inputs.dtype).float()
                        relative_error = (actual - expected).norm() / expected.norm()
                        self.assertLess(relative_error.item(), 0.002)

    @torch.inference_mode()
    def test_relative_decode_with_sink_and_gate(self):
        from eole.triton.relative_attention import relative_attention_decode

        rng = torch.Generator(device="cuda").manual_seed(17)
        for window, position in ((None, 80), (73, 12), (73, 206)):
            with self.subTest(window=window, position=position):

                def random(shape):
                    return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

                q = random((1, 1, 4, 32))
                k, v = random((1, 2, 97, 32)), random((1, 2, 97, 32))
                bias, sink, gate = random((1, 4, 1, 51)), random((1, 1, 4)), random((1, 1, 128))
                positions = torch.tensor([position], device="cuda")
                distance = positions[:, None] - torch.arange(97, device="cuda")
                if window:
                    distance = distance.remainder(97)
                valid = (distance >= 0) & (distance <= position)
                if window:
                    valid = valid & (distance < window)
                rel = bias.gather(-1, distance.clamp(0, 50).expand(1, 4, 1, -1))
                rel = rel.masked_fill((distance < 0) | (distance > 50), 0)
                logits = (q.transpose(1, 2) @ k.repeat_interleave(2, dim=1).transpose(-1, -2)) * 32**-0.5
                scores = (logits + rel).masked_fill(~valid, -torch.inf)
                probs = torch.cat((scores, sink.transpose(1, 2).unsqueeze(-1)), dim=-1).float().softmax(-1)
                out = probs[..., :-1].to(q.dtype) @ v.repeat_interleave(2, dim=1)
                expected = (out.transpose(1, 2).flatten(-2).float() * gate.float().sigmoid()).to(q.dtype)
                actual = relative_attention_decode(q, k, v, bias, sink, gate, positions, window)
                torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.02)

    @torch.inference_mode()
    def test_fused_attention_probabilities(self):
        for window, position in ((None, 6), (7, 3), (7, 11)):
            with self.subTest(window=window, position=position):
                from eole.triton.looped_decoder import attention_probabilities

                device, dtype = "cuda", torch.bfloat16
                rng = torch.Generator(device=device).manual_seed(1)
                dots = torch.randn(1, 4, 1, 7, device=device, dtype=dtype, generator=rng)
                bias = torch.randn(1, 4, 1, 5, device=device, dtype=dtype, generator=rng)
                sink = torch.randn(1, 1, 4, device=device, dtype=dtype, generator=rng)
                positions = torch.tensor([position], device=device)
                distances = positions[:, None] - torch.arange(7, device=device)
                if window:
                    distances = distances.remainder(7)
                relative = bias.gather(-1, distances.clamp(0, 4).expand_as(dots))
                relative = relative.masked_fill((distances < 0) | (distances >= 5), 0)
                scores = (dots * 0.25 + relative).masked_fill((distances < 0) | (distances > position), -torch.inf)
                expected = torch.cat((scores, sink.transpose(1, 2).unsqueeze(-1)), dim=-1).float().softmax(-1)[..., :-1]
                actual = attention_probabilities(dots, bias, sink, positions, window, 0.25)
                torch.testing.assert_close(actual, expected.to(dtype), rtol=0.008, atol=0)
