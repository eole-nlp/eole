"""Local translation using converted Eole text checkpoints."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Literal

import torch

from eole.api.document_batches import translate_batches
from eole.api.execution import local_gpu_ranks
from eole.config.run import PredictConfig, RerankingConfig
from eole.constants import DefaultTokens
from eole.predict.engine import InferenceEnginePY
from eole.models.hf_resolver import is_hf_model_id, resolve_preconverted_eole_hf_repo
from eole.predict import GeneratorLM, Translator, get_infer_class
from eole.predict.rerank import TranslationCandidate, build_qe, rank_candidates
from eole.predict.translation_utils import TranslationRequest, check_placeholders, translation_prompt
from eole.data.chat_template import render_chat_template
from eole.data.documents import Document


@dataclass(frozen=True)
class TranslationResult:
    """One translated segment. Quality is the raw metric value, not a probability."""

    source: str
    translation: str
    quality_score: float | None = None
    metric: str | None = None
    higher_is_better: bool | None = None
    candidates: tuple[TranslationCandidate, ...] = ()


@dataclass(frozen=True)
class TranslatedDocument:
    """Reconstructed document and results in source order."""

    translation: str
    segments: tuple[TranslationResult, ...]


def _checkpoint(model, revision):
    path = os.path.expanduser(os.fspath(model))
    if not path.strip():
        raise ValueError("model must be a nonempty checkpoint path or repository ID")
    if is_hf_model_id(path):
        resolved = resolve_preconverted_eole_hf_repo(path, revision=revision)
        if not resolved:
            raise ValueError(f"Cannot resolve {path} as a converted Eole checkpoint")
        path = resolved
    elif revision:
        raise ValueError("revision requires a Hugging Face repository ID")
    if not (Path(path) / "config.json").is_file() or not (Path(path) / "vocab.json").is_file():
        raise ValueError(f"Expected a converted Eole checkpoint at {path}")
    return str(path)


class TranslationPipeline:
    """Reuse a single translation engine across calls. Use one caller at a time.

    Decoder-only checkpoints use their chat template and require a target language.
    Encoder-decoder checkpoints receive raw text in their trained direction.
    Use devices=[] for CPU or consecutive visible GPU indices starting at zero.
    Multiple GPUs use one worker per device on this host. Quality estimation
    runs once on the ordered translations in the calling process.
    """

    def __init__(
        self,
        model: str | Path,
        *,
        device: Literal["cpu", "cuda"] | None = None,
        devices: Sequence[int] | None = None,
        parallel_mode: Literal["data_parallel", "tensor_parallel"] = "data_parallel",
        master_port: int = 10000,
        revision: str | None = None,
        compute_dtype: str | None = None,
        batch_size: int = 1,
        beam_size: int = 1,
        n_best: int | None = None,
        rerank: bool = False,
        quality_weight: float = 1.0,
        keep_quality_model: bool = False,
        max_tokens: int = 512,
        quality_model: str | Path | None = None,
        quality_device: Literal["cpu", "cuda"] | None = None,
        metric: str = "EOLE-COMET-KIWI",
    ):
        if device is not None and devices is not None:
            raise ValueError("Specify either device or devices")
        if device not in (None, "cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        if any(type(n) is not int or n < 1 for n in (batch_size, beam_size, max_tokens)):
            raise ValueError("batch_size, beam_size and max_tokens must be positive integers")
        if parallel_mode not in ("data_parallel", "tensor_parallel"):
            raise ValueError("parallel_mode must be data_parallel or tensor_parallel")
        if type(master_port) is not int or not 1 <= master_port <= 65535:
            raise ValueError("master_port must be between 1 and 65535")
        if n_best is None:
            n_best = beam_size if rerank else 1
        if type(n_best) is not int or not 1 <= n_best <= beam_size:
            raise ValueError("n_best must be between 1 and beam_size")
        if rerank and (quality_model is None or n_best < 2):
            raise ValueError("Reranking requires quality_model and at least two candidates")
        if not rerank and (n_best != 1 or quality_weight != 1.0):
            raise ValueError("Set rerank=True to select from multiple candidates or change quality_weight")
        self._keep_quality_model = keep_quality_model
        self._scorer = None
        ranks = local_gpu_ranks(devices) if devices is not None else ([0] if device == "cuda" else [])
        if parallel_mode == "tensor_parallel" and len(ranks) < 2:
            raise ValueError("tensor_parallel requires at least two visible GPUs")
        if quality_device not in (None, "cpu", "cuda"):
            raise ValueError("quality_device must be 'cpu' or 'cuda'")
        if quality_device is not None and quality_model is None:
            raise ValueError("quality_device requires quality_model")
        required = max(len(ranks), int(quality_device == "cuda"))
        if required and torch.cuda.device_count() < required:
            raise ValueError(f"Translation requires {required} visible CUDA device(s)")
        if len(ranks) > 1 and (not torch.distributed.is_available() or not torch.distributed.is_nccl_available()):
            raise ValueError("Multi-GPU translation requires PyTorch with NCCL")
        device = "cuda" if ranks else "cpu"
        self._quality = None
        if quality_model is not None:
            quality_device = quality_device or device
            self._quality = RerankingConfig(
                scorer=metric,
                weight=quality_weight,
                model_path=os.fspath(quality_model),
                device=quality_device,
                compute_dtype="fp32" if quality_device == "cpu" else "fp16",
                batch_size=batch_size,
            )
        path = _checkpoint(model, revision)
        self._config = PredictConfig(
            model_path=path,
            src="in-memory",
            gpu_ranks=ranks,
            world_size=max(1, len(ranks)),
            parallel_mode=parallel_mode,
            master_ip="127.0.0.1",
            master_port=master_port,
            compute_dtype=compute_dtype or ("fp32" if device == "cpu" else "bf16"),
            self_attn_backend="pytorch",
            batch_size=batch_size,
            batch_type="sents",
            beam_size=beam_size,
            n_best=n_best,
            top_k=1 if beam_size == 1 else 0,
            top_p=0.0,
            max_length=max_tokens,
            max_length_ratio=0,
            min_length=0,
            self_speculative_decoding=False,
        )
        kind = get_infer_class(self._config.model)
        if kind not in (GeneratorLM, Translator) or self._config.data_type != "text":
            raise ValueError("Expected a text translation or instruction checkpoint")
        self._instruction = kind is GeneratorLM
        self._engine = InferenceEnginePY(self._config)

    def __enter__(self):
        if self._engine is None:
            raise RuntimeError("TranslationPipeline is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def release_quality_model(self):
        """Drop the cached scorer and its weights without closing translation."""
        self._scorer = None

    def _quality_scorer(self):
        if not self._keep_quality_model:
            return build_qe(self._quality)
        if self._scorer is None:
            self._scorer = build_qe(self._quality)
            self._scorer.keep_model = True
        return self._scorer

    def close(self):
        """Stop the engine and release its model references."""
        self.release_quality_model()
        if self._engine is not None:
            engine, self._engine = self._engine, None
            engine.terminate(release_weights=True)

    def translate(self, text: str, **options) -> TranslationResult:
        """Translate one segment with the same options as translate_batch."""
        return self.translate_batch([text], **options)[0]

    def translate_batch(
        self,
        texts: list[str],
        *,
        source_lang: str = "auto",
        target_lang: str | None = None,
        glossary: dict[str, str] | None = None,
        estimate_quality: bool = False,
    ) -> list[TranslationResult]:
        """Translate nonempty segments in order. Pass language names for instruction models."""
        return self._translate_segments(texts, "text", source_lang, target_lang, glossary, estimate_quality)

    def translate_document(
        self,
        text: str,
        *,
        format: str = "text",
        source_lang: str = "auto",
        target_lang: str | None = None,
        glossary: dict[str, str] | None = None,
        estimate_quality: bool = False,
        chunk_size: int = 200,
        on_progress: Callable[[int, int], None] | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> TranslatedDocument:
        """Translate paragraphs, JSON string values or subtitle cues, preserving their surrounding structure."""
        if format not in ("text", "markdown", "json", "srt", "vtt"):
            raise ValueError("Expected text, markdown, json, srt or vtt")
        if self._engine is None:
            raise RuntimeError("TranslationPipeline is closed")
        document = Document(text, format, max_segments=None)
        sources = [segment.text for segment in document.segments]
        results = translate_batches(
            sources,
            lambda batch: self._translate_segments(batch, format, source_lang, target_lang, glossary, estimate_quality),
            chunk_size=chunk_size,
            on_progress=on_progress,
            checkpoint_dir=checkpoint_dir,
            identity=lambda: [
                text,
                format,
                source_lang,
                target_lang,
                glossary,
                estimate_quality,
                self._document_config(),
            ],
        )
        document.outputs = {i: result.translation for i, result in enumerate(results)}
        return TranslatedDocument(document.render(), tuple(results))

    def _document_config(self):
        if self._engine is None:
            raise RuntimeError("TranslationPipeline is closed")
        config = self._config
        return [
            str(Path(config.model_path[0]).resolve()),
            config.beam_size,
            config.n_best,
            config.max_length,
            str(config.compute_dtype),
            config.batch_size,
            config.parallel_mode,
            config.world_size,
            self._quality.model_dump(mode="json") if self._quality else None,
        ]

    def _translate_segments(self, texts, format, source_lang, target_lang, glossary, estimate_quality):
        if self._engine is None:
            raise RuntimeError("TranslationPipeline is closed")
        if not isinstance(texts, (list, tuple)) or any(not isinstance(s, str) or not s.strip() for s in texts):
            raise ValueError("Expected a sequence of nonempty text segments")
        if estimate_quality and self._quality is None:
            raise ValueError("Set quality_model to estimate translation quality")
        if not texts:
            return []
        if self._instruction:
            if not isinstance(source_lang, str) or not source_lang.strip():
                raise ValueError("Use a source language name or 'auto'")
            source_lang = source_lang.strip()
            if not isinstance(target_lang, str) or target_lang.strip().lower() in ("", "auto"):
                raise ValueError("An instruction model requires target_lang")
            target_lang = target_lang.strip()
            if target_lang.casefold() == source_lang.casefold():
                raise ValueError("Choose different source and target languages")
            if glossary is not None and not isinstance(glossary, dict):
                raise ValueError("glossary must map source terms to translations")
            terms = [{"source": k, "target": v} for k, v in (glossary or {}).items()]
            inputs = []
            for text in texts:
                request = TranslationRequest(
                    model=self._config.model_path[0],
                    text=text,
                    source=source_lang,
                    target=target_lang,
                    glossary=terms,
                    format=format,
                )
                inputs.append(
                    render_chat_template(
                        [{"role": "user", "content": translation_prompt(request, text)}],
                        config=self._config,
                        chat_template=self._config.chat_template,
                        model_path=request.model,
                        model_id=request.model,
                    )
                )
        else:
            if source_lang != "auto" or target_lang is not None or glossary:
                raise ValueError("Fixed-direction models take raw text without language or glossary instructions")
            inputs = list(texts)
        scores, _, groups = self._engine.infer_list(inputs)
        if self._engine.output_limit_reached:
            raise ValueError("Translation reached max_tokens. Increase the limit or split the source segments.")
        if len(groups) != len(texts):
            raise RuntimeError("Expected one translation group per input segment")
        if self._config.n_best > 1:
            return self._select(texts, groups, scores, format)
        if any(len(group) != 1 for group in groups):
            raise RuntimeError("Expected one translation per input segment")
        outputs = [_validated(src, group[0], format, i) for i, (src, group) in enumerate(zip(texts, groups), 1)]
        if not estimate_quality:
            return [TranslationResult(src, tgt) for src, tgt in zip(texts, outputs)]
        scorer = self._quality_scorer()
        scores = [float(s) for s in scorer.score_segments(outputs, None, list(texts))]
        if len(scores) != len(texts) or not all(map(math.isfinite, scores)):
            raise ValueError("Expected one finite quality score per input segment")
        return [
            TranslationResult(src, tgt, score, self._quality.scorer, scorer.higher_is_better)
            for src, tgt, score in zip(texts, outputs, scores)
        ]

    def _select(self, texts, groups, scores, format):
        predictions, generation, ranks = [], [], []
        if scores is None or len(scores) != len(groups):
            raise RuntimeError("Missing beam scores")
        for i, (src, group, values) in enumerate(zip(texts, groups, scores), 1):
            if len(group) != len(values) or len(group) != self._config.n_best:
                raise RuntimeError(f"Unexpected beam count in segment {i}")
            valid, weights, positions = [], [], []
            for rank, (text, value) in enumerate(zip(group, values), 1):
                try:
                    valid.append(_validated(src, text, format, i))
                except ValueError:
                    continue
                weights.append(value)
                positions.append(rank)
            if not valid:
                raise ValueError(f"No valid translation candidates in segment {i}")
            predictions.append(valid)
            generation.append(weights)
            ranks.append(positions)
        scorer = self._quality_scorer()
        ranked = rank_candidates(texts, generation, predictions, self._quality, scorer, ranks=ranks)
        return [
            TranslationResult(
                src, rows[0].text, rows[0].quality_score, self._quality.scorer, scorer.higher_is_better, tuple(rows)
            )
            for src, rows in zip(texts, ranked)
        ]


def _validated(src, text, format, index):
    tgt = text.replace(DefaultTokens.SEP, "\n").strip()
    if not tgt:
        raise ValueError(f"Empty translation in segment {index}")
    check_placeholders(src, tgt, index)
    if format in ("srt", "vtt") and (len(src.splitlines()) != len(tgt.splitlines()) or "-->" in tgt):
        raise ValueError(f"Invalid translated subtitle in segment {index}")
    return tgt
