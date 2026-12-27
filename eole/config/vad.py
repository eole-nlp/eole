"""Checkpoint metadata and speech boundary defaults for auxiliary VAD models."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from eole.config.config import Config
from eole.constants import VADDefaults

SILERO_WEIGHTS = "model.00.safetensors"


class VADInferenceConfig(Config):
    threshold: float = Field(default=VADDefaults.THRESHOLD, gt=0, le=1, description="Speech probability threshold.")
    min_speech_duration_ms: int = Field(
        default=VADDefaults.MIN_SPEECH_DURATION_MS, ge=0, description="Discard speech no longer than this."
    )
    min_silence_duration_ms: int = Field(
        default=VADDefaults.MIN_SILENCE_DURATION_MS, ge=0, description="Silence needed to end a speech interval."
    )
    speech_pad_ms: int = Field(default=VADDefaults.SPEECH_PAD_MS, ge=0, description="Pad each end of speech.")


class SileroModelConfig(Config):
    architecture: Literal["silero_vad"] = Field(description="Native Silero voice activity detector.")
    version: Literal["6.2"] = Field(description="Silero checkpoint family.")
    sample_rates: tuple[Literal[8000], Literal[16000]] = Field(
        default=(8000, 16000), description="Network sample rates in Hz, in ascending order."
    )
    window_duration_ms: Literal[32] = Field(default=32, description="Length of each scoring window in ms.")
    hidden_size: Literal[128] = Field(default=128, description="Silero recurrent hidden size.")


class SileroCheckpointConfig(Config):
    model: SileroModelConfig = Field(description="Architecture and version of the detector.")
    inference: VADInferenceConfig = Field(default_factory=VADInferenceConfig, description="Speech boundary defaults.")

    @classmethod
    def v6_2(cls):
        return cls(model=SileroModelConfig(architecture="silero_vad", version="6.2"))


def resolve_silero_checkpoint(path: str | Path) -> tuple[SileroCheckpointConfig, Path]:
    """Validate the local package without opening weights, including during --check-config."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"vad.model_path must point to an existing checkpoint directory: {path}")
    config = SileroCheckpointConfig.model_validate_json((path / "config.json").read_bytes())
    weights = path / SILERO_WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(f"Missing Silero VAD weights: {weights}")
    return config, weights
