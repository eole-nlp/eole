"""Guards for the per-architecture validators in ``eole/config/models.py``.

Each architecture declares *what* its encoder and decoder are, as class
attributes, and inherits the two validators that act on them. These tests keep
the duplicates from coming back and keep the attributes in sync with the
``architecture`` discriminator.
"""

import ast
import unittest
from pathlib import Path
from typing import Literal, get_args, get_origin

import eole
from eole.config import models

MODELS_PATH = Path(eole.__file__).resolve().parent / "config" / "models.py"
SHARED_VALIDATORS = {"default_architecture", "encoder_decoder_type"}

MODEL_CONFIGS = (
    models.CustomModelConfig,
    models.RnnModelConfig,
    models.CnnModelConfig,
    models.TransformerModelConfig,
    models.TransformerLMModelConfig,
    models.VisionTransformerLMModelConfig,
    models.WhisperModelConfig,
    models.Wav2Vec2ModelConfig,
    models.CohereASRV2ModelConfig,
    models.TransformerEncoderModelConfig,
    models.TransformerEncoderScorerModelConfig,
    models.TransformerEncoderDecoderScorerModelConfig,
)


class ArchitectureValidatorTests(unittest.TestCase):
    """The validators live on BaseModelConfig; architectures only set attributes."""

    def test_validators_are_defined_once(self):
        tree = ast.parse(MODELS_PATH.read_text(encoding="utf-8"))
        definers = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef)
            for item in node.body
            if isinstance(item, ast.FunctionDef) and item.name in SHARED_VALIDATORS
        }
        self.assertEqual(definers, {"BaseModelConfig"}, "declare the values as class attributes instead")

    def test_architecture_name_matches_the_discriminator(self):
        for config_class in MODEL_CONFIGS:
            annotation = config_class.model_fields["architecture"].annotation
            if get_origin(annotation) is not Literal:
                continue
            with self.subTest(model=config_class.__name__):
                self.assertEqual(config_class._architecture_name, get_args(annotation)[0])

    def test_architecture_is_tagged_when_absent(self):
        self.assertEqual(models.RnnModelConfig().architecture, "rnn")
        self.assertEqual(models.WhisperModelConfig().architecture, "whisper")
        self.assertEqual(models.build_model_config({"architecture": "cnn"}).architecture, "cnn")

    def test_encoder_decoder_types_are_forced_without_dropping_the_section(self):
        config = models.RnnModelConfig(encoder={"hidden_size": 8}, decoder={"hidden_size": 8})
        self.assertEqual(config.encoder.encoder_type, "rnn")
        self.assertEqual(config.decoder.decoder_type, "rnn")
        self.assertEqual(config.encoder.hidden_size, 8)

    def test_one_sided_architectures_set_only_their_side(self):
        lm = models.TransformerLMModelConfig()
        self.assertIsNone(lm.encoder)
        self.assertEqual(lm.decoder.decoder_type, "transformer")

        encoder_only = models.TransformerEncoderModelConfig()
        self.assertEqual(encoder_only.encoder.encoder_type, "transformer")
        self.assertIsNone(encoder_only.decoder)


if __name__ == "__main__":
    unittest.main()


def test_encoder_accepts_legacy_absolute_positions():
    config = models.TransformerEncoderModelConfig(embeddings={"position_encoding": True})
    assert config.embeddings.position_encoding_type == "SinusoidalInterleaved"
