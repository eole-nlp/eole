"""Encoder-side CTC and mel-frame boundary projections for speech alignment."""

import torch
from torch import nn
from torch.nn import functional as F


class WordBoundaryBlock(nn.Module):
    def __init__(self, width, kernel, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(1, width)
        self.conv = nn.Conv1d(width, width, kernel, dilation=dilation, padding=dilation * (kernel // 2))
        self.pw = nn.Conv1d(width, width, 1)

    def forward(self, x):
        return x + self.pw(F.gelu(self.conv(self.norm(x))))


class WordBoundaryHead(nn.Module):
    def __init__(self, encoder, config):
        super().__init__()
        width = config.hidden_size
        self.enc_proj = nn.Conv1d(encoder.hidden_size, width, 1)
        self.subframe_embeddings = nn.Parameter(torch.zeros(encoder.subsampling_factor, width))
        self.mel_proj = nn.Conv1d(encoder.num_mel_bins, width, 5, padding=2)
        self.blocks = nn.Sequential(
            *(WordBoundaryBlock(width, config.kernel_size, dilation) for dilation in config.word_boundary_dilations)
        )
        self.out = nn.Conv1d(width, 2, 1)

    def forward(self, states, mel):
        x = self.enc_proj(states.transpose(1, 2)).transpose(1, 2)
        x = (x.unsqueeze(2) + self.subframe_embeddings).flatten(1, 2)
        x = x[:, : mel.size(-1)].transpose(1, 2) + self.mel_proj(mel)
        return self.out(self.blocks(x)).transpose(1, 2)


class AudioAlignmentHead(nn.Module):
    def __init__(self, encoder, config):
        super().__init__()
        self.layers = (config.word_timestamp_layer, config.word_boundary_layer)
        self.subsampling_factor = encoder.subsampling_factor
        self.ctc = nn.Conv1d(encoder.hidden_size, config.vocab_size, 1)
        self.boundary = WordBoundaryHead(encoder, config)

    def required_layers(self, refine):
        return self.layers if refine else self.layers[:1]

    def forward(self, hidden, row, mel, classes, *, refine=True):
        """Project one unpadded utterance onto the classes in its transcript."""
        timestamp_layer, boundary_layer = self.layers
        frames = (mel.size(-1) + self.subsampling_factor - 1) // self.subsampling_factor
        # A 1x1 convolution is a linear map. Keep the full vocabulary in storage dtype,
        # projecting only the target classes and blank in FP32 instead of all 15k classes.
        ids = torch.as_tensor(classes, device=mel.device)
        weight = self.ctc.weight.index_select(0, ids).squeeze(-1).float()
        bias = self.ctc.bias.index_select(0, ids).float()
        logits = F.linear(hidden[timestamp_layer][row, :frames].float(), weight, bias)
        if not refine:
            return logits, None
        # GroupNorm reduces over time, so padded frames would change the boundary scores.
        states = hidden[boundary_layer][row : row + 1, :frames].float()
        boundaries = self.boundary(states, mel.unsqueeze(0).float())[0]
        return logits, boundaries
