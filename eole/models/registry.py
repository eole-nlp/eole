"""Pick the model class that implements a model config.

The config classes describe an architecture; the classes in
:mod:`eole.models.model` implement them. This module is the single place that
maps one to the other, so adding an architecture means adding one branch here
instead of touching every caller.
"""


def get_model_class(model_config):
    """Return the model class that builds ``model_config``."""
    from eole.models.model import (
        AudioEncoderDecoderModel,
        DecoderModel,
        EncoderDecoderModel,
        EncoderDecoderScoringModel,
        EncoderModel,
        EncoderScoringModel,
        VisionEncoderDecoderModel,
        Wav2Vec2Model,
    )

    if model_config is None:
        raise ValueError(
            "Model config is missing. Expected an EOLE model directory with a valid config.json. "
            "If this is a local model path, ensure it points to an EOLE-converted model directory "
            "containing config.json, vocab.json, and model.*.safetensors. If this is a Hugging Face "
            "model ID, ensure it is either a supported HF Transformers model or a pre-converted EOLE model repo."
        )
    architecture = getattr(model_config, "architecture", None)
    if architecture == "transformer_encoder_scorer":
        return EncoderScoringModel
    if architecture == "transformer_encoder_decoder_scorer":
        return EncoderDecoderScoringModel
    if architecture == "wav2vec2":
        return Wav2Vec2Model
    if model_config.decoder is None:
        return EncoderModel
    if model_config.encoder is None:
        return DecoderModel
    if model_config.encoder.encoder_type == "vision":
        return VisionEncoderDecoderModel
    if getattr(model_config.encoder, "data_type", "text") == "audio":
        return AudioEncoderDecoderModel
    return EncoderDecoderModel
