"""Compatibility imports for eole.scorers.comet_inputs."""

from eole.scorers.comet_inputs import (
    CometScorerTransformConfig,
    build_comet_sentencepiece_transform,
    uses_kiwi_pair_inputs,
    encode_comet_texts_to_ids,
    build_comet_training_rows,
    encode_comet_texts_to_ids_and_offsets,
)

__all__ = [
    "CometScorerTransformConfig",
    "build_comet_sentencepiece_transform",
    "uses_kiwi_pair_inputs",
    "encode_comet_texts_to_ids",
    "build_comet_training_rows",
    "encode_comet_texts_to_ids_and_offsets",
]
