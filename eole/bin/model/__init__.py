"""Commands of ``eole model``."""

from eole.bin.base import build_commands

COMMANDS = build_commands(
    __name__,
    ("average", "average_models", "AverageModels", "Average the weights of several checkpoints"),
    ("lora", "lora_weights", "LoraWeights", "Merge LoRA weights into a base model"),
    ("extract_embeddings", "extract_embeddings", "ExtractEmbeddings", "Export source and target embeddings to files"),
    ("release", "release_model", "ReleaseModel", "Repackage a model directory (not implemented yet)"),
)
