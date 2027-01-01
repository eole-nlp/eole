"""Speech recognition and forced alignment with a reusable native engine."""

from dataclasses import dataclass
import json
import os

import torch

from eole.api.execution import InferencePipeline, inference_config
from eole.predict import AUDIO_PREDICTORS
from eole.predict.audio.transcription import _join_transcriptions
from eole.predict.engine import InferenceEnginePY


@dataclass(frozen=True)
class TimedText:
    """Text with absolute start and end times in seconds."""

    text: str
    start: float
    end: float
    score: float | None = None
    alignment_error: str | None = None
    unaligned_words: tuple[dict, ...] = ()


def _timed(rows):
    return tuple(
        TimedText(
            row["text"],
            float(row["start"]),
            float(row["end"]),
            row.get("score"),
            row.get("alignment_error"),
            tuple(row.get("unaligned_words", ())),
        )
        for row in rows
    )


@dataclass(frozen=True)
class Transcript:
    text: str
    segments: tuple[TimedText, ...] = ()
    words: tuple[TimedText, ...] = ()
    language: str | None = None
    task: str = "transcribe"

    def to_srt(self) -> str:
        from .subtitles import render_subtitles

        return render_subtitles(self.segments, "srt")

    def to_vtt(self) -> str:
        from .subtitles import render_subtitles

        return render_subtitles(self.segments, "vtt")


@dataclass(frozen=True)
class AlignmentResult:
    text: str
    words: tuple[TimedText, ...]
    alignment_error: str | None
    unaligned_words: tuple[dict, ...]


AudioInput = str | os.PathLike | torch.Tensor


def _audio(value: AudioInput):
    if isinstance(value, (str, os.PathLike)):
        return os.fspath(value)
    if isinstance(value, torch.Tensor) and value.ndim == 1 and value.is_floating_point():
        return value
    raise ValueError("Expected an audio path or a mono floating-point waveform")


class TranscriptionPipeline(InferencePipeline):
    """Transcribe paths or mono waveforms at the checkpoint sample rate."""

    def __init__(
        self,
        model,
        *,
        revision=None,
        device=None,
        devices=None,
        master_port=10000,
        batch_size=1,
        compute_dtype=None,
        beam_size=1,
        vad=None,
        alignment=None,
        language=None
    ):
        if type(beam_size) is not int or beam_size < 1:
            raise ValueError("beam_size must be a positive integer")
        self._config = config = inference_config(
            model,
            revision,
            device,
            devices,
            "data_parallel",
            master_port,
            batch_size,
            compute_dtype,
            beam_size=beam_size,
            top_k=1 if beam_size == 1 else 0,
            data_type="audio",
            vad=vad,
            alignment=alignment,
            language=language,
            self_attn_backend="pytorch",
        )
        self._architecture = config.model.architecture
        if self._architecture not in AUDIO_PREDICTORS:
            raise ValueError("Expected a Whisper, Cohere Transcribe or Wav2Vec2 checkpoint")
        if self._architecture == "wav2vec2" and beam_size != 1:
            raise ValueError("Wav2Vec2 requires greedy decoding (beam_size=1)")
        self._engine = InferenceEnginePY(config)

    def transcribe(self, audio: AudioInput, **options) -> Transcript:
        return self.transcribe_batch([audio], **options)[0]

    def transcribe_batch(
        self,
        audios: list[AudioInput] | tuple[AudioInput, ...],
        *,
        language=None,
        timestamps="none",
        task="transcribe",
        vad_mode="none",
        initial_prompt=None,
        condition_on_previous_text=False,
        transcript_mode="verbatim",
        refine_word_timestamps=True
    ) -> list[Transcript]:
        engine = self._active()
        if not isinstance(audios, (list, tuple)):
            raise ValueError("Expected a sequence of recordings")
        if timestamps not in ("none", "segment", "word", "both"):
            raise ValueError("Unknown timestamps mode")
        if self._architecture != "whisper" and (task != "transcribe" or initial_prompt or condition_on_previous_text):
            raise ValueError("Only Whisper supports translation and decoder prompts")
        if self._architecture != "cohere_asr_v2" and transcript_mode != "verbatim":
            raise ValueError("Clean transcripts require Cohere Transcribe")
        if self._architecture == "wav2vec2" and vad_mode != "none":
            raise ValueError("Wav2Vec2 does not support VAD")
        if not audios:
            return []
        language = language or self._config.language
        settings = dict(
            language=language,
            timestamps="both" if timestamps == "word" else timestamps,
            task=task,
            vad_mode=vad_mode,
            initial_prompt=initial_prompt,
            condition_on_previous_text=condition_on_previous_text,
            transcript_mode=transcript_mode,
            refine_word_timestamps=refine_word_timestamps,
        )
        groups = engine.infer_list([_audio(v) for v in audios], settings=settings)[2]
        if len(groups) != len(audios) or any(len(group) != 1 for group in groups):
            raise RuntimeError("Expected one transcript per recording")
        results = []
        for (raw,) in groups:
            if timestamps == "none":
                result = Transcript(raw, language=language, task=task or "transcribe")
            elif timestamps == "segment":
                segments = _timed(json.loads(raw))
                text = (
                    _join_transcriptions([s.text for s in segments], language)
                    if self._architecture == "cohere_asr_v2"
                    else " ".join(s.text for s in segments)
                )
                result = Transcript(text, segments, language=language, task=task or "transcribe")
            else:
                data = json.loads(raw)
                meta = data["meta"]
                result = Transcript(
                    data["text"],
                    _timed(data["segments"]) if timestamps == "both" else (),
                    _timed(data["words"]),
                    meta["language"],
                    meta["task"],
                )
            results.append(result)
        return results

    def align(self, audio: AudioInput, text: str, *, language=None, refine_word_timestamps=None) -> AlignmentResult:
        data = self._active().align_audio(
            _audio(audio), text, language=language, refine_word_timestamps=refine_word_timestamps
        )
        return AlignmentResult(
            data["text"], _timed(data["words"]), data["alignment_error"], tuple(data["unaligned_words"])
        )
