"""Outer capture must not leave layers on the bound compilation path."""

import unittest
from unittest.mock import Mock, patch

import torch
from types import SimpleNamespace, MethodType

from eole.decoders.transformer import TransformerDecoder


class TestMode2DecoderGraph(unittest.TestCase):
    def test_bound_layer_flags_are_restored_on_success_and_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                layers = [SimpleNamespace(), SimpleNamespace()]

                def forward(emb, *, tgt_pad_mask):
                    self.assertTrue(all(layer._use_bound_graph for layer in layers))
                    if fail:
                        raise RuntimeError("capture failed")
                    return emb, tgt_pad_mask

                decoder = SimpleNamespace(transformer_layers=layers, _forward_eager=forward)
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "capture failed"):
                        TransformerDecoder._forward_mode2_graph(decoder, "emb", tgt_pad_mask="mask")
                else:
                    self.assertEqual(
                        TransformerDecoder._forward_mode2_graph(decoder, "emb", tgt_pad_mask="mask"), ("emb", "mask")
                    )
                self.assertTrue(all(not layer._use_bound_graph for layer in layers))

    def test_mode2_verifier_captures_eager_program_without_whole_decoder_compilation(self):
        decoder = SimpleNamespace(
            transformer_layers=[], _verify_graph=None, _verify_buffer_signature=None, _forward_eager=Mock()
        )
        decoder._make_decoder_graph = MethodType(TransformerDecoder._make_decoder_graph, decoder)
        runner = Mock()
        with patch("eole.decoders.transformer.EOLE_COMPILE_MODE", "2"), patch(
            "torch.compile", side_effect=AssertionError("mode 2 must not compile the whole decoder")
        ), patch("eole.decoders.decoder_graph.DecoderGraph", return_value=runner) as factory:
            TransformerDecoder._replay_verifier(decoder, "emb", {"tgt_pad_mask": "mask"})
        factory.assert_called_once_with(decoder._forward_eager, decoder._forward_eager)
        runner.assert_called_once_with("emb", tgt_pad_mask="mask")

    def test_mode2_outer_decode_capture_keeps_non_graph_layer_fallback(self):
        decoder = SimpleNamespace(_decode_graph=None, _forward_mode2_graph=Mock(), _forward_eager=Mock())
        decoder._make_decoder_graph = MethodType(TransformerDecoder._make_decoder_graph, decoder)
        runner = Mock()
        with patch("eole.decoders.transformer.EOLE_COMPILE_MODE", "2"), patch(
            "torch.compile", side_effect=AssertionError("mode 2 must not compile the whole decoder")
        ), patch("eole.decoders.decoder_graph.DecoderGraph", return_value=runner) as factory:
            TransformerDecoder._replay_decoder(decoder, "emb", {"tgt_pad_mask": "mask"})
        factory.assert_called_once_with(decoder._forward_mode2_graph, decoder._forward_mode2_graph)
        runner.assert_called_once_with("emb", tgt_pad_mask="mask")

    def test_single_token_mtp_tail_avoids_legacy_graph_trees(self):
        decoder = SimpleNamespace(
            has_extended_cache=False,
            residual_mixer=None,
            _verify_graph_request_allowed=True,
            _can_replay_verifier=Mock(return_value=False),
            _can_replay_decoder=Mock(side_effect=lambda emb, kwargs, **opts: opts.get("for_warmup", False)),
            _replay_decoder=Mock(return_value="uncaptured"),
            _forward_eager=Mock(),
        )
        emb = torch.zeros(1, 1, 4)
        mask = torch.zeros(1, 1, 1, dtype=torch.bool)
        with patch("eole.decoders.transformer.EOLE_COMPILE_MODE", "2"), patch(
            "eole.decoders.transformer.EOLE_TORCH_COMPILE", True
        ):
            self.assertEqual(TransformerDecoder.forward(decoder, emb, tgt_pad_mask=mask), "uncaptured")
        decoder._replay_decoder.assert_called_once_with(emb, {"tgt_pad_mask": mask}, capture=False)
        decoder._forward_eager.assert_not_called()


class TestMode2TensorParallelMTP(unittest.TestCase):
    def test_head_uses_non_graph_compilation_and_restores_flags(self):
        from eole.modules.speculation.mtp import MTPHead

        for failure in (False, True):
            with self.subTest(failure=failure):

                class Layer(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.self_attn = SimpleNamespace(parallel_gpu=2)
                        self._use_bound_graph = False

                    def forward(self, inputs, **kwargs):
                        self_test.assertTrue(self._use_bound_graph)
                        if failure:
                            raise RuntimeError("injected head failure")
                        return inputs

                self_test = self
                layer = Layer()
                head = SimpleNamespace(layer=layer, training=False)
                with torch.no_grad(), patch("eole.modules.speculation.mtp.EOLE_TORCH_COMPILE", True), patch(
                    "eole.modules.speculation.mtp.EOLE_COMPILE_MODE", "2"
                ):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError, "head failure"):
                            MTPHead._run_layer(head, "inputs")
                    else:
                        self.assertEqual(MTPHead._run_layer(head, "inputs"), "inputs")
                self.assertFalse(layer._use_bound_graph)
