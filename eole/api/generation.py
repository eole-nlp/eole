"""Decoder-only generation with per-prompt usage and incremental text output."""

from collections.abc import Iterator
from dataclasses import dataclass
import math
from threading import Event
from typing import Literal

from eole.api.execution import InferencePipeline, inference_config
from eole.constants import DefaultTokens
from eole.data.chat_template import render_chat_template
from eole.predict import GeneratorLM, get_infer_class
from eole.predict.engine import InferenceEnginePY


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: Literal["stop", "length"]


def _stops(stop):
    if stop is None:
        return ()
    values = [stop] if isinstance(stop, str) else stop
    if not isinstance(values, (list, tuple)) or any(not isinstance(s, str) or not s for s in values):
        raise ValueError("Expected nonempty stop strings")
    return tuple(values)


def _cut(text, stops):
    return min((text.index(s) for s in stops if s in text), default=len(text))


def _settings(limit, temperature, top_k, top_p):
    if type(limit) is not int or limit < 1:
        raise ValueError("max_tokens must be a positive integer")
    if type(top_k) is not int or top_k < 0 or not 0 <= top_p <= 1 or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Invalid sampling settings")
    # Two zero filters select beam search. Use the full distribution for temperature-only sampling.
    if temperature == 0:
        top_k, top_p = 1, 0.0
    elif not top_k and not top_p:
        top_p = 1.0
    return dict(max_length=limit, temperature=temperature or 1.0, top_k=top_k, top_p=top_p)


class GenerationPipeline(InferencePipeline):
    """Use one engine per pipeline. Exhaust or close each stream before another call."""

    def __init__(
        self,
        model,
        *,
        revision=None,
        device=None,
        devices=None,
        parallel_mode="data_parallel",
        master_port=10000,
        batch_size=1,
        compute_dtype=None,
        max_tokens=256,
        self_attn_backend="pytorch",
        self_speculative_decoding=False,
        self_speculative_num_tokens=3,
        dflash2_model=None
    ):
        _settings(max_tokens, 0, 1, 0)
        self._config = config = inference_config(
            model,
            revision,
            device,
            devices,
            parallel_mode,
            master_port,
            batch_size,
            compute_dtype,
            beam_size=1,
            top_k=1,
            max_length=max_tokens,
            self_attn_backend=self_attn_backend,
            self_speculative_decoding=self_speculative_decoding or dflash2_model is not None,
            self_speculative_num_tokens=self_speculative_num_tokens,
            dflash2_model=dflash2_model,
        )
        if get_infer_class(config.model) is not GeneratorLM or config.data_type != "text":
            raise ValueError("Generation requires a decoder-only text model")
        self._engine = InferenceEnginePY(config)

    def _options(self, max_tokens, temperature, top_k, top_p):
        limit = self._config.max_length if max_tokens is None else max_tokens
        if type(limit) is int and limit > self._config.max_length:
            raise ValueError("max_tokens exceeds the pipeline limit")
        settings = _settings(limit, temperature, top_k, top_p)
        if self._config.self_speculative_decoding and settings["top_k"] != 1:
            raise ValueError("Speculative generation requires greedy decoding")
        return settings

    def generate(self, prompt: str, **options) -> GenerationResult:
        return self.generate_batch([prompt], **options)[0]

    def generate_batch(
        self, prompts: list[str] | tuple[str, ...], *, max_tokens=None, temperature=0.0, top_k=0, top_p=0.0, stop=None
    ) -> list[GenerationResult]:
        """Generate one result per input. Completion counts precede stop-string trimming."""
        engine = self._active()
        if not isinstance(prompts, (list, tuple)) or any(not isinstance(p, str) or not p.strip() for p in prompts):
            raise ValueError("Expected a sequence of nonempty text prompts")
        if not prompts:
            return []
        stops = _stops(stop)
        settings = self._options(max_tokens, temperature, top_k, top_p)
        groups = engine.infer_list(list(prompts), settings=dict(settings, collect_usage=True))[2]
        usage = engine.generation_usage
        if len(groups) != len(prompts) or len(usage) != len(groups):
            raise RuntimeError("Missing generations or token counts")
        results = []
        for (text,), (source, count, limited) in zip(groups, usage):
            text = text.replace(DefaultTokens.SEP, "\n")
            end = _cut(text, stops)
            reason = "length" if limited and end == len(text) else "stop"
            results.append(GenerationResult(text[:end], source, count, reason))
        return results

    def _prompt(self, messages, enable_thinking):
        if (
            not isinstance(messages, list)
            or not messages
            or any(
                not isinstance(m, dict) or not isinstance(m.get("role"), str) or not isinstance(m.get("content"), str)
                for m in messages
            )
        ):
            raise ValueError("Expected chat messages with a role and text content")
        path = self._config.model_path[0]
        return render_chat_template(
            messages,
            chat_template=self._config.chat_template,
            model_path=path,
            model_id=path,
            config=self._config,
            enable_thinking=enable_thinking,
        )

    def chat(self, messages: list[dict[str, str]], *, enable_thinking=False, **options) -> GenerationResult:
        return self.generate(self._prompt(messages, enable_thinking), **options)

    def stream_chat(self, messages: list[dict[str, str]], *, enable_thinking=False, **options) -> Iterator[str]:
        return self.stream(self._prompt(messages, enable_thinking), **options)

    def stream(self, prompt: str, *, max_tokens=None, temperature=0.0, top_k=0, top_p=0.0, stop=None) -> Iterator[str]:
        engine = self._active()
        if self._config.world_size != 1:
            raise ValueError("Streaming requires a single process")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty prompt")
        settings = self._options(max_tokens, temperature, top_k, top_p)
        stops = _stops(stop)
        keep = max(map(len, stops), default=1) - 1
        cancel = Event()
        chunks = engine.infer_list_stream(prompt, settings=settings, generation_stats={}, cancel_event=cancel)
        pending = ""
        try:
            for chunk in chunks:
                pending += chunk.replace(DefaultTokens.SEP, "\n")
                end = _cut(pending, stops)
                if end < len(pending):
                    cancel.set()
                    if end:
                        yield pending[:end]
                    return
                if len(pending) > keep:
                    split = len(pending) - keep
                    yield pending[:split]
                    pending = pending[split:]
            if pending:
                yield pending
        finally:
            cancel.set()
            for _ in chunks:
                pass
