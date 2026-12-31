"""Select a local reference aligner independently of transcription and VAD."""

import json
from functools import cached_property, partial
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch

from eole.config.inference import InferenceConfig
from eole.config.models import build_model_config
from eole.data.vocab_io import dict_to_vocabs, validate_ctc_tokens


@runtime_checkable
class SpeechAligner(Protocol):
    """Time a spoken transcript on a mono waveform, without decoding it."""

    sample_rate: int

    def align_audio(
        self,
        waveform: torch.Tensor,
        text: str,
        *,
        language: str | None = None,
        refine_word_timestamps: bool | None = None,
    ) -> dict:
        """Return text, words in seconds, alignment_error and indexed unaligned_words."""
        ...


class AlignmentProvider(SpeechAligner, Protocol):
    def target_counts(self, texts: list[str], language: str | None) -> list[int]:
        """Count each segment's targets using the same segmentation as align_audio."""
        ...


def _wav2vec2(path, model):
    from eole.predict.audio.wav2vec2 import Wav2Vec2CTC

    if model.ctc_vocab_size is None:
        raise ValueError("Wav2Vec2 alignment requires a CTC head.")
    vocabs = dict_to_vocabs(json.loads((path / "vocab.json").read_text(encoding="utf-8")))
    if len(vocabs["tgt"]) != model.ctc_vocab_size:
        raise ValueError("Wav2Vec2 vocabulary size does not match the CTC head.")
    validate_ctc_tokens(vocabs["tgt"].ids_to_tokens, vocabs.get("specials"), model.word_delimiter_token)
    return partial(Wav2Vec2CTC.from_checkpoint, model, vocabs)


def _cohere(path, model):
    from tokenizers import Tokenizer
    from eole.predict.alignment.cohere import CohereAlignment, CohereWordAligner

    tokenizer_path = path / "tokenizer.json"
    alignment_path = path / "alignment_tokenizer/tokenizer.json"
    if not model.alignment_head or not tokenizer_path.is_file() or not alignment_path.is_file():
        raise ValueError("Cohere alignment requires alignment heads and both tokenizers; reconvert the model.")
    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        aligner = CohereWordAligner(tokenizer, alignment_path, model)
    except Exception as error:
        raise ValueError(f"Invalid Cohere alignment tokenizer: {error}") from error
    if tokenizer.normalizer is None or tokenizer.decoder is None:
        raise ValueError("Cohere alignment requires a tokenizer with a normalizer and decoder.")
    return partial(CohereAlignment.from_checkpoint, model, aligner)


ALIGNMENT_PROVIDERS = {"wav2vec2": _wav2vec2, "cohere_asr_v2": _cohere}


def audio_sample_rate(model):
    return getattr(model, "audio_features", model.encoder).sample_rate


def resolve_alignment_checkpoint(path, sample_rate):
    """Check metadata and bind a loader without opening weights or changing MODEL_PATH."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"alignment.model_path must point to an existing local checkpoint directory: {path}")
    metadata = json.loads((path / "config.json").read_text(encoding="utf-8"))
    config = metadata.get("model") if isinstance(metadata, dict) else None
    if not isinstance(config, dict) or config.get("architecture") not in ALIGNMENT_PROVIDERS:
        raise ValueError("alignment.model_path must be a converted Eole checkpoint supporting reference alignment.")
    model = build_model_config(config)
    if audio_sample_rate(model) != sample_rate:
        raise ValueError(f"The alignment model must match the transcription sample rate ({sample_rate} Hz).")
    if not any(shard.is_file() for shard in path.glob("model.*.safetensors")):
        raise FileNotFoundError(f"Missing alignment weights: {path / 'model.*.safetensors'}")
    return ALIGNMENT_PROVIDERS[model.architecture](path, model)


def load_aligner(path, sample_rate, device="cpu") -> AlignmentProvider:
    """Load a converted reference aligner without constructing a transcription engine."""
    load = resolve_alignment_checkpoint(path, sample_rate)
    config = InferenceConfig(model_path=str(path), compute_dtype="fp32", self_attn_backend="pytorch")
    # Initializing CPU modules between windows must not advance the decoder's sampling RNG.
    with torch.random.fork_rng(devices=[]):
        return load(config, torch.device(device))


class ExternalAligner:
    """One lazy, predictor-local provider for references and committed transcription windows."""

    def __init__(self, config, sample_rate, device):
        self.path = config.alignment.model_path
        self.sample_rate = sample_rate
        self.device = device
        self.language = config.language
        self.refine = config.refine_word_timestamps

    @cached_property
    def provider(self) -> AlignmentProvider:
        return load_aligner(self.path, self.sample_rate, self.device)

    def align_audio(self, waveform, text, *, language=None, refine_word_timestamps=None):
        if language is None:
            language = self.language
        if refine_word_timestamps is None and not self.refine:
            refine_word_timestamps = False
        return self.provider.align_audio(
            waveform, text, language=language, refine_word_timestamps=refine_word_timestamps
        )

    def align_segments(self, waveform, segments, *, offset, language, refine):
        """Align a window jointly, then restore recording times and segment-local diagnostics."""
        texts = [s["text"] for s in segments]
        text = " ".join(texts)
        if not text.strip():
            return []
        # Default to each provider's own timing; only some have a boundary head.
        result = self.provider.align_audio(
            waveform, text, language=language, refine_word_timestamps=None if refine else False
        )
        if result["alignment_error"]:
            _report_errors(self.provider, result, segments, texts, language)
        for word in result["words"]:
            for edge in ("start", "end"):
                word[edge] = (offset + round(word[edge] * self.sample_rate)) / self.sample_rate
        return result["words"]


def _report_errors(provider, result, segments, texts, language):
    missing = result["unaligned_words"]
    if len(segments) == 1 or not missing:
        for segment in segments:
            segment.update(alignment_error=result["alignment_error"], unaligned_words=missing)
        return
    start = 0
    for segment, count in zip(segments, provider.target_counts(texts, language), strict=True):
        skipped = [
            dict(item, index=item["index"] - start) for item in missing if start <= item["index"] < start + count
        ]
        if skipped:
            segment.update(alignment_error=f"Could not align {len(skipped)} word(s).", unaligned_words=skipped)
        start += count


def build_aligner(config, sample_rate, device):
    return ExternalAligner(config, sample_rate, device) if config.alignment else None
