"""Wav2Vec2 encoder for raw mono waveforms."""

import torch
from torch import nn
from torch.nn import functional as F

from eole.encoders.encoder import AudioEncoderBase
from eole.encoders.transformer import TransformerEncoderLayer


class Wav2Vec2Encoder(AudioEncoderBase):
    def __init__(self, encoder_config, running_config=None):
        super().__init__()
        cfg = encoder_config
        self.normalize = cfg.normalize
        self.stride = self.receptive_field = 1
        self.convolutions = nn.ModuleList()
        channels = 1
        for width, kernel, stride in zip(cfg.conv_dim, cfg.conv_kernel, cfg.conv_stride):
            self.convolutions.append(nn.Conv1d(channels, width, kernel, stride, bias=False))
            self.receptive_field += (kernel - 1) * self.stride
            self.stride *= stride
            channels = width
        self.feature_norm = nn.GroupNorm(cfg.conv_dim[0], cfg.conv_dim[0])
        self.projection_norm = nn.LayerNorm(channels, eps=cfg.norm_eps)
        self.projection = nn.Linear(channels, cfg.hidden_size)
        self.position = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(
                cfg.hidden_size, cfg.hidden_size, cfg.pos_kernel, padding=cfg.pos_kernel // 2, groups=cfg.pos_groups
            ),
            dim=2,
        )
        self.layer_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.transformer_layers = nn.ModuleList(TransformerEncoderLayer(cfg, running_config) for _ in range(cfg.layers))

    def output_lengths(self, lengths, enc_out=None):
        frames = (lengths - self.receptive_field) // self.stride + 1
        return frames.clamp_min(0) if torch.is_tensor(frames) else max(0, frames)

    def forward(self, waveform, pad_mask=None):
        """Encode equal-length clips. Padding would change the first convolution's group statistics."""
        if pad_mask is not None or waveform.ndim != 2 or not waveform.is_floating_point():
            raise ValueError("Wav2Vec2 requires unpadded floating-point waveforms [batch, samples].")
        if waveform.size(1) < self.receptive_field:
            raise ValueError(f"Wav2Vec2 needs at least {self.receptive_field} samples.")
        x = waveform.float()
        if self.normalize:
            variance, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
            x = (x - mean) * torch.rsqrt(variance + 1e-7)
        x = x.unsqueeze(1).to(self.convolutions[0].weight.dtype)
        for index, conv in enumerate(self.convolutions):
            x = conv(x)
            if index == 0:
                x = self.feature_norm(x)
            x = F.gelu(x)
        x = self.projection(self.projection_norm(x.transpose(1, 2)))
        # Even kernels produce one extra position on the right.
        positions = self.position(x.transpose(1, 2))[:, :, : x.size(1)]
        x = self.layer_norm(x + F.gelu(positions.transpose(1, 2)))
        for layer in self.transformer_layers:
            x = layer(x, attn_mask=None)
        return x, None
