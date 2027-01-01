"""Configuration and source projection checks independent of Hugging Face."""

import pytest
import torch

from eole.config.models import TransformerDecoderConfig, TransformerEncoderConfig
from eole.modules.attention.multi_headed_attn import SelfMHA


@pytest.mark.parametrize("types", [[], ["full_attention"], ["full_attention", "unknown"]])
def test_encoder_layer_types(types):
    with pytest.raises(ValueError, match="layer_types"):
        TransformerEncoderConfig(layers=2, layer_types=types)


def test_merged_attention_config():
    with pytest.raises(ValueError, match="cross_attention_hidden_size"):
        TransformerDecoderConfig(hidden_size=64, merged_attention=True, cross_attention_hidden_size=32)
    indexed = dict(group_size=2, token_budget=4, heads=2, head_dim=8)
    with pytest.raises(ValueError, match="indexed_attention"):
        TransformerDecoderConfig(merged_attention=True, indexed_attention=indexed)


@pytest.mark.parametrize("post_rope", [False, True])
def test_merged_source_normalization(post_rope):
    config = TransformerDecoderConfig(
        hidden_size=16,
        heads=2,
        head_dim=8,
        merged_attention=True,
        key_norm=post_rope,
        qk_norm_post_rope=post_rope,
        value_norm=True,
    )
    attention = SelfMHA(config)
    source = torch.randn(2, 3, 16)
    for projection in (attention.linear_keys, attention.linear_values):
        projection.reset_parameters()
    key, value = attention.project_source(source)
    torch.testing.assert_close(key, attention.linear_keys(source).view(2, 3, 2, 8))
    torch.testing.assert_close(value, attention.v_norm(attention.linear_values(source).view(2, 3, 2, 8)))
