"""Native Silero VAD v6.2 inference."""

import torch
from torch import nn
from torch.nn import functional as F

from eole.config.vad import SileroCheckpointConfig, resolve_silero_checkpoint
from eole.modules.vad.vad import VADBase


class SileroVAD(VADBase):
    """Score 32 ms windows at one sample rate, with no stream state on the model."""

    _WINDOWS_PER_BLOCK = 1024

    def __init__(self, sample_rate=16000, *, config: SileroCheckpointConfig | None = None):
        config = config or SileroCheckpointConfig.v6_2()
        model_config = config.model
        if not isinstance(sample_rate, int) or sample_rate not in model_config.sample_rates:
            raise ValueError("Silero VAD requires a sample rate of 8000 or 16000 Hz.")
        hop_length = sample_rate * model_config.window_duration_ms // 1000
        super().__init__(sample_rate, hop_length, inference=config.inference)
        self.window_size = self.hop_length
        self.context_size = self.window_size // 8
        n_fft = self.window_size // 2
        bins = n_fft // 2 + 1
        self.register_buffer("stft_basis", torch.zeros(2 * bins, 1, n_fft))
        self.encoder = nn.ModuleList(
            [
                nn.Conv1d(bins, 128, 3, padding=1),
                nn.Conv1d(128, 64, 3, stride=2, padding=1),
                nn.Conv1d(64, 64, 3, stride=2, padding=1),
                nn.Conv1d(64, 128, 3, padding=1),
            ]
        )
        self.rnn = nn.LSTM(128, model_config.hidden_size, batch_first=True)
        self.output = nn.Conv1d(model_config.hidden_size, 1, 1)

    @classmethod
    def from_file(cls, path, sample_rate=16000, *, token=None, revision=None):
        """Load one sample rate from a local checkpoint directory or Hugging Face model ID."""
        from eole.models import load_safetensors_shards
        from eole.models.hf_resolver import is_hf_model_id, resolve_preconverted_eole_hf_repo

        if isinstance(path, str) and is_hf_model_id(path):
            directory = resolve_preconverted_eole_hf_repo(
                path, token=token, revision=revision, expected_architecture="silero_vad"
            )
            if directory is None:
                raise FileNotFoundError(f"Could not resolve a converted Silero VAD checkpoint from {path}.")
            path = directory
        elif revision is not None:
            raise ValueError("vad.revision requires a Hugging Face model ID in vad.model_path")
        config = resolve_silero_checkpoint(path)
        with torch.device("meta"):
            model = cls(sample_rate, config=config)
        prefix = f"{sample_rate}."
        shards, index = load_safetensors_shards(path)
        state = {
            key.removeprefix(prefix): shards[i].get_tensor(key) for key, i in index.items() if key.startswith(prefix)
        }
        model.load_state_dict(state, assign=True)
        return model.eval()

    def forward(self, window, state=None):
        """Score ``(batch, window_size)`` samples and return ``(batch,)`` probabilities and next state.

        Pass the returned state to the next window of the same streams, or None to start a new recording.
        """
        if window.ndim != 2 or window.size(1) != self.window_size or not window.is_floating_point():
            raise ValueError(f"Expected a batch of {self.window_size}-sample floating-point windows.")
        scores, state = self._score_block(window, state)
        return scores[:, 0], state

    def _score_block(self, audio, state):
        """Score whole windows in each stream, carrying context and recurrent state between blocks."""
        if state is None:
            context, hidden = audio.new_zeros(audio.size(0), self.context_size), None
        else:
            context, (h, c) = state
            hidden = (h.unsqueeze(0), c.unsqueeze(0))

        # Each window sees the preceding samples on the left and its own reflected right edge.
        samples = torch.cat((context, audio), dim=1)
        windows = samples.unfold(1, self.context_size + self.window_size, self.window_size)
        batch, steps, _ = windows.shape
        windows = F.pad(windows.flatten(0, 1), (0, self.context_size), mode="reflect")
        spectrum = F.conv1d(windows.unsqueeze(1), self.stft_basis, stride=self.window_size // 4)
        real, imag = spectrum.chunk(2, dim=1)
        x = (real.square() + imag.square()).sqrt()
        for conv in self.encoder:
            x = conv(x).relu()

        # Restore the time axis after the independent convolutions.
        x, (h, c) = self.rnn(x.squeeze(-1).unflatten(0, (batch, steps)), hidden)
        scores = self.output(x.transpose(1, 2).relu()).squeeze(1).sigmoid()
        return scores, (audio[:, -self.context_size :].clone(), (h[0], c[0]))

    @torch.inference_mode()
    def probabilities(self, waveform: torch.Tensor) -> torch.Tensor:
        """Score a mono floating-point recording, zero-padding only the final partial window."""
        if waveform.ndim != 1 or not waveform.is_floating_point():
            raise ValueError("Expected a mono floating-point waveform.")
        if not waveform.numel():
            return self.stft_basis.new_empty(0)

        scores = []
        state = None
        for block in waveform.split(self._WINDOWS_PER_BLOCK * self.window_size):
            block = block.to(self.stft_basis)
            padding = -block.numel() % self.window_size
            if padding:
                block = F.pad(block, (0, padding))
            probabilities, state = self._score_block(block.unsqueeze(0), state)
            scores.append(probabilities[0])
        return torch.cat(scores)
