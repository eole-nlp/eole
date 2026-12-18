"""Commands listed at the top level of the CLI."""

from eole.bin.base import build_commands

COMMANDS = build_commands(
    __name__,
    ("train", "train", "Train", "Train or fine-tune a model from a YAML config"),
    ("predict", "predict", "Predict", "Run inference with a trained or converted model"),
    ("build_vocab", "build_vocab", "BuildVocab", "Build a vocabulary from transformed corpus samples"),
    ("serve", "serve", "Serve", "Serve models over an HTTP API"),
    ("doctor", "doctor", "Doctor", "Report the installed variant, CUDA kernels, and optional backends"),
)
