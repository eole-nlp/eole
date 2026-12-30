"""Base class for encoders."""

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Any, Union
import torch
import torch.nn as nn


class EncoderBase(nn.Module, ABC):
    """
    Abstract base encoder class defining the interface for all encoders.

    Used by:
        - eole.Models.EncoderDecoderModel
        - eole.Models.EncoderModel
    """

    @abstractmethod
    def forward(
        self, emb: Union[torch.Tensor, list], pad_mask: Optional[torch.Tensor] = None, **kwargs
    ) -> Tuple[torch.Tensor, Optional[Any]]:
        """
        Encode input embeddings or images.

        Args:
            emb: Input embeddings (batch, src_len, dim) for text encoders,
                 or list of images for vision encoders
            pad_mask: Padding mask (batch, src_len) for text encoders.
                     False for actual values, True for padding.
                     May be None for vision encoders.
            **kwargs: Additional encoder-specific arguments

        Returns:
            Tuple containing:
                - enc_out: Encoder output for attention (batch, src_len, hidden_size)
                - enc_final_hs: Final hidden state or None
                  For RNN: (num_layers * directions, batch, hidden_size)
                  For LSTM: tuple of (hidden, cell)
                  For Transformer/CNN/Vision: None
        """
        raise NotImplementedError

    def update_dropout(self, dropout: float, attention_dropout: Optional[float] = None) -> None:
        """
        Update dropout rates dynamically.

        Args:
            dropout: General dropout rate
            attention_dropout: Attention-specific dropout rate (if applicable)
        """
        # Default implementation - subclasses override as needed
        pass


class AudioEncoderBase(EncoderBase):
    """Encode waveforms or mel features directly, without source token embeddings."""

    def output_lengths(self, lengths, enc_out):
        """Fixed audio windows use every output frame. Variable-length encoders override this."""
        return torch.full((enc_out.size(0),), enc_out.size(1), device=enc_out.device, dtype=torch.long)
