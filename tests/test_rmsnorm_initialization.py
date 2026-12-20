"""Fresh decoder training must start with unit effective RMSNorm scales."""

import pytest
import torch

from eole.config.run import TrainConfig
from eole.inputters.inputter import build_vocab
from eole.models.model import DecoderModel
from eole.modules.attention.rmsnorm import RMSNorm


@pytest.mark.parametrize("method", ["normal", "xavier_uniform"])
@pytest.mark.parametrize("norm,scale", [("rms", 1.0), ("gemma-rms", 0.0)])
def test_decoder_rmsnorm_initialization(tmp_path, method, norm, scale):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("a\nb\n")
    config = TrainConfig(
        data={"dummy": {"path_src": str(vocab)}},
        src_vocab=str(vocab),
        share_vocab=True,
        training={"param_init_method": method, "self_attn_backend": "pytorch"},
        model={
            "architecture": "transformer_lm",
            "layers": 1,
            "hidden_size": 16,
            "heads": 2,
            "head_dim": 8,
            "transformer_ff": 32,
            "layer_norm": norm,
            "query_norm": True,
            "key_norm": True,
            "embeddings": {"word_vec_size": 16},
        },
    )
    vocabs = build_vocab(config, {"src": [], "tgt": []})
    model = DecoderModel.for_training(config.model, vocabs, config.training, device_id=-1)
    norms = [module for module in model.modules() if isinstance(module, RMSNorm)]
    assert norms
    for module in norms:
        torch.testing.assert_close(module.weight, torch.full_like(module.weight, scale))
        x = torch.randn(2, 3, module.weight.numel())
        torch.testing.assert_close(module(x), torch.nn.functional.rms_norm(x, x.shape[-1:], eps=module.eps))
