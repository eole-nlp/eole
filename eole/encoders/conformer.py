"""FastConformer encoder for variable-length speech features."""

import torch.nn as nn
import torch.nn.functional as F

from eole.constants import LayerNorm
from eole.encoders.encoder import AudioEncoderBase
from eole.modules.attention.multi_headed_attn import SelfMHA
from eole.modules.attention.rope import build_rope
from eole.modules.mlp.transformer_mlp import MLP
from eole.utils.misc import sequence_mask


class Conv2dSubsampler(nn.Module):
    """Reduce time and frequency, masking padding between convolutions."""

    def __init__(self, config):
        super().__init__()
        channels = config.subsampling_channels
        layers = [nn.Conv2d(1, channels, 3, stride=2, padding=1), nn.SiLU()]
        for _ in range(2):
            layers.extend(
                [
                    nn.Conv2d(channels, channels, 3, stride=2, padding=1, groups=channels),
                    nn.Conv2d(channels, channels, 1),
                    nn.SiLU(),
                ]
            )
        self.layers = nn.ModuleList(layers)
        freq = (config.num_mel_bins + config.subsampling_factor - 1) // config.subsampling_factor
        self.linear = nn.Linear(channels * freq, config.hidden_size)

    def forward(self, features, lengths):
        x = features.transpose(1, 2).unsqueeze(1).to(self.layers[0].weight.dtype)
        pad = sequence_mask(lengths, x.size(2))
        x = x.masked_fill(pad[:, None, :, None], 0)
        for layer in self.layers:
            x = layer(x)
            if not isinstance(layer, nn.Conv2d):
                continue
            if layer.stride[0] == 2:
                lengths = (lengths + 1) // 2
                pad = sequence_mask(lengths, x.size(2))
            x = x.masked_fill(pad[:, None, :, None], 0)
        return self.linear(x.transpose(1, 2).flatten(2)), pad


class ConformerConvolution(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        kernel = config.conv_kernel_size
        bias = config.convolution_bias
        self.pointwise_conv1 = nn.Conv1d(width, 2 * width, 1, bias=bias)
        self.depthwise_conv = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width, bias=bias)
        self.batch_norm = nn.BatchNorm1d(width)
        self.pointwise_conv2 = nn.Conv1d(width, width, 1, bias=bias)

    def train(self, mode=True):
        super().train(mode)
        # Frozen encoders and adapters must not modify unsaved running statistics.
        if not self.batch_norm.weight.requires_grad:
            self.batch_norm.eval()
        return self

    def forward(self, x, pad, valid_frames):
        x = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        x = self.depthwise_conv(x.masked_fill(pad[:, None, :], 0))
        norm = self.batch_norm
        if not norm.training:
            x = norm(x)
        elif valid_frames.numel() == 1:
            # A single subsampled frame cannot supply a batch variance.
            x = F.batch_norm(x, norm.running_mean, norm.running_var, norm.weight, norm.bias, eps=norm.eps)
        else:
            frames = x.transpose(1, 2).flatten(0, 1)
            normalized = norm(frames.index_select(0, valid_frames))
            x = frames.index_copy(0, valid_frames, normalized).view_as(x.transpose(1, 2)).transpose(1, 2)
        return self.pointwise_conv2(F.silu(x)).transpose(1, 2)


class ConformerLayer(nn.Module):
    def __init__(self, config, running_config):
        super().__init__()
        self.ffn_scale = config.feed_forward_residual_scale
        norm = LayerNorm[config.layer_norm]
        self.norm_feed_forward1 = norm(config.hidden_size, eps=config.norm_eps)
        self.feed_forward1 = MLP(config, running_config)
        self.norm_self_att = norm(config.hidden_size, eps=config.norm_eps)
        self.self_attn = SelfMHA(config, running_config, is_decoder=False)
        self.norm_conv = norm(config.hidden_size, eps=config.norm_eps)
        self.conv = ConformerConvolution(config)
        self.norm_feed_forward2 = norm(config.hidden_size, eps=config.norm_eps)
        self.feed_forward2 = MLP(config, running_config)

    def forward(self, x, pad, attn_mask, rope, valid_frames):
        x = x + self.ffn_scale * self.feed_forward1(self.norm_feed_forward1(x))
        attn, _ = self.self_attn(self.norm_self_att(x), attn_mask=attn_mask, position_embeddings=rope)
        x = x + attn
        x = x + self.conv(self.norm_conv(x), pad, valid_frames)
        return x + self.ffn_scale * self.feed_forward2(self.norm_feed_forward2(x))


class ConformerEncoder(AudioEncoderBase):
    """Map (batch, mels, frames) to subsampled encoder states."""

    def __init__(self, encoder_config, running_config=None):
        super().__init__()
        self.subsampler = Conv2dSubsampler(encoder_config)
        self.subsampling_factor = encoder_config.subsampling_factor
        self.rope = build_rope(encoder_config)
        self.transformer_layers = nn.ModuleList(
            ConformerLayer(encoder_config, running_config) for _ in range(encoder_config.layers)
        )
        self.layer_norm = LayerNorm[encoder_config.layer_norm](encoder_config.hidden_size, eps=encoder_config.norm_eps)

    def output_lengths(self, lengths, enc_out):
        return (lengths + self.subsampling_factor - 1) // self.subsampling_factor

    def forward(self, features, pad_mask=None, *, lengths=None, return_layers=(), layers_only=False, **kwargs):
        if lengths is None:
            if pad_mask is None:
                raise ValueError("ConformerEncoder requires lengths or a padding mask.")
            lengths = (~pad_mask).reshape(features.size(0), -1).sum(-1)
        x, pad = self.subsampler(features, lengths)
        attn_mask = (~pad)[:, None, None, :]
        # Reuse the unpadded positions across all training BatchNorm layers.
        valid_frames = attn_mask.flatten().nonzero().flatten() if self.training else None
        rope = self.rope.update(x.size(1))
        if rope is not None:
            rope = rope[: x.size(1)]
        # Alignment taps are zero-based block outputs, before the final norm.
        hidden = {} if return_layers else None
        last_layer = max(return_layers) if layers_only and return_layers else None
        for index, layer in enumerate(self.transformer_layers):
            x = layer(x, pad, attn_mask, rope, valid_frames)
            if index in return_layers:
                hidden[index] = x
                if index == last_layer:
                    return None, hidden
        return self.layer_norm(x), hidden
