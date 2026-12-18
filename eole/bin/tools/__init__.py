"""Commands of ``eole tools``."""

from eole.bin.base import build_commands

COMMANDS = build_commands(
    __name__,
    ("LM_scoring", "LM_scoring", "LMScoring", "Score sequences with a language model"),
    ("eval_hellaswag", "hellaswag", "EvalHellaswag", "Evaluate a model on HellaSwag"),
    ("run_mmlu", "run_mmlu", "RunMMLU", "Evaluate a model on MMLU"),
    ("load_test", "load_test", "LoadTest", "Send concurrent requests to a running Eole server"),
    ("mbr_bleu", "mbr_bleu", "MBRBleu", "Rerank n-best hypotheses with MBR-BLEU"),
    ("oracle_bleu", "oracle_bleu", "OracleBleu", "Select the BLEU-oracle hypothesis of each n-best list"),
    ("oracle_comet", "oracle_comet", "OracleComet", "Select the COMET-oracle hypothesis of each n-best list"),
    ("embeddings_to_torch", "embeddings_to_torch", "EmbeddingsToTorch", "Convert pretrained embeddings to torch"),
    ("spm_to_vocab", "spm_to_vocab", "SpmtoVocab", "Convert a SentencePiece model to an Eole vocab file"),
)
