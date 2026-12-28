"""Base class for voice activity detectors."""

from abc import ABC, abstractmethod

import torch
from torch import nn

from eole.config.vad import VADInferenceConfig


class VADBase(nn.Module, ABC):
    """Score speech at regular intervals, independently of the analysis window size."""

    def __init__(self, sample_rate: int, hop_length: int, *, inference: VADInferenceConfig | None = None):
        super().__init__()
        if sample_rate <= 0 or hop_length <= 0:
            raise ValueError("VAD sample rate and hop length must be positive.")
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.inference = inference or VADInferenceConfig()

    @abstractmethod
    def probabilities(self, waveform: torch.Tensor) -> torch.Tensor:
        """Score one mono floating-point recording at ``sample_rate`` Hz with fresh state.

        Return a 1-D tensor of speech probabilities. Score ``i`` starts at sample
        ``i * hop_length``. Include the final partial hop, if any.
        """
        raise NotImplementedError
