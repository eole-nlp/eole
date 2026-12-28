"""Commands of ``eole convert``."""

from eole.bin.base import build_commands

COMMANDS = build_commands(
    __name__,
    ("HF", "convert_HF", "LlamaHFConverter", "Convert a Hugging Face checkpoint to the Eole format"),
    ("GGUF", "convert_gguf", "GGUFConverter", "Convert a GGUF checkpoint to the Eole format"),
    ("T5", "convert_T5", "T5Converter", "Convert a T5 checkpoint to the Eole format"),
    ("COMET", "convert_COMET", "CometConverter", "Convert a COMET checkpoint for scoring"),
    ("MetricX", "convert_MetricX", "MetricXConverter", "Convert a MetricX checkpoint for scoring"),
    ("silero", "convert_silero", "SileroConverter", "Convert a Silero VAD checkpoint to the Eole format"),
    ("onmt_config", "convert_onmt_config", "OnmtConfigConverter", "Convert an OpenNMT-py config"),
)
