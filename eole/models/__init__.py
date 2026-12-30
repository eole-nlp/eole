"""Model architectures, checkpoint loading, and the config to class registry.

The public surface is deliberate: import from here rather than reaching into the
modules, so a rename inside :mod:`eole.models.model` stays local. Submodules that
pull heavy or deferred dependencies (``hf_loader``, which imports the Hugging Face
checkpoint reader) are not re-exported here on purpose.
"""

from eole.models.checkpoint_io import CheckpointLoader, load_safetensors_shards
from eole.models.model import (
    AudioAlignmentModel,
    AudioEncoderDecoderModel,
    BaseModel,
    DecoderModel,
    EncoderDecoderModel,
    EncoderDecoderScoringModel,
    EncoderModel,
    EncoderScoringModel,
    ModelOutput,
    VisionEncoderDecoderModel,
    Wav2Vec2Model,
    build_adapter,
    build_decoder,
    build_encoder,
    build_src_emb,
    build_tgt_emb,
)
from eole.models.registry import get_model_class

__all__ = [
    "AudioAlignmentModel",
    "AudioEncoderDecoderModel",
    "BaseModel",
    "CheckpointLoader",
    "DecoderModel",
    "EncoderDecoderModel",
    "EncoderDecoderScoringModel",
    "EncoderModel",
    "EncoderScoringModel",
    "ModelOutput",
    "VisionEncoderDecoderModel",
    "Wav2Vec2Model",
    "build_adapter",
    "build_decoder",
    "build_encoder",
    "build_src_emb",
    "build_tgt_emb",
    "get_model_class",
    "load_safetensors_shards",
]
