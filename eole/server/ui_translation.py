"""Translation-specific prompts and structure-preserving text jobs for the UI."""

import json
from time import perf_counter

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from eole.predict.generator import GeneratorLM
from eole.server.model import is_audio_model, require_model
from eole.server.ui_runtime import event
from eole.predict.translation_utils import TranslationRequest, check_placeholders, translation_prompt
from eole.data.documents import Document

# Tencent Hy-MT3 model card, including the first 38 Hy-MT2 targets.
# Preserve the workspace's existing names for the original Kazakh and Mongolian scripts.
LANGUAGE_CODES = {
    "Chinese": "zh",
    "Italian": "it",
    "Khmer": "km",
    "English": "en",
    "German": "de",
    "Burmese": "my",
    "French": "fr",
    "Vietnamese": "vi",
    "Persian": "fa",
    "Portuguese": "pt",
    "Malay": "ms",
    "Gujarati": "gu",
    "Spanish": "es",
    "Indonesian": "id",
    "Urdu": "ur",
    "Japanese": "ja",
    "Filipino": "tl",
    "Telugu": "te",
    "Turkish": "tr",
    "Hindi": "hi",
    "Marathi": "mr",
    "Russian": "ru",
    "Traditional Chinese": "zh-TR",
    "Hebrew": "he",
    "Arabic": "ar",
    "Polish": "pl",
    "Bengali": "bn",
    "Korean": "ko",
    "Czech": "cs",
    "Tamil": "ta",
    "Thai": "th",
    "Dutch": "nl",
    "Ukrainian": "uk",
    "Tibetan": "bo",
    "Mongolian": "mn",
    "Cantonese": "yue",
    "Kazakh": "kk",
    "Uyghur": "ug",
    "Greek": "el",
    "Welsh": "cy",
    "Sinhala": "si",
    "Romanian": "ro",
    "Catalan": "ca",
    "Punjabi": "pa",
    "Hungarian": "hu",
    "Galician": "gl",
    "Sindhi": "sd",
    "Bulgarian": "bg",
    "Basque": "eu",
    "Assamese": "as",
    "Serbian": "sr",
    "Afrikaans": "af",
    "Odia": "or",
    "Croatian": "hr",
    "Luxembourgish": "lb",
    "Kannada": "kn",
    "Slovak": "sk",
    "Maltese": "mt",
    "Malayalam": "ml",
    "Slovenian": "sl",
    "Esperanto": "eo",
    "Sanskrit": "sa",
    "Albanian": "sq",
    "Yiddish": "yi",
    "Lao": "lo",
    "Macedonian": "mk",
    "Armenian": "hy",
    "Javanese": "jv",
    "Belarusian": "be",
    "Georgian": "ka",
    "Sundanese": "su",
    "Lithuanian": "lt",
    "Azerbaijani": "az",
    "Cebuano": "ceb",
    "Latvian": "lv",
    "Uzbek": "uz",
    "Waray": "war",
    "Estonian": "et",
    "Kyrgyz": "ky",
    "Swahili": "sw",
    "Finnish": "fi",
    "Turkmen": "tk",
    "Amharic": "am",
    "Swedish": "sv",
    "Tajik": "tg",
    "Somali": "so",
    "Danish": "da",
    "Tatar": "tt",
    "Malagasy": "mg",
    "Norwegian": "nb",
    "Bashkir": "ba",
    "Haitian Creole": "ht",
    "Norwegian Nynorsk": "nn",
    "Kurdish": "ku",
    "Cyrillic Kazakh": "kk-Cyrl",
    "Icelandic": "is",
    "Central Kurdish": "ckb",
    "Cyrillic Mongolian": "mn-Cyrl",
    "Irish": "ga",
    "Pashto": "ps",
    "Scottish Gaelic": "gd",
    "Nepali": "ne",
}
LANGUAGES = sorted(list(LANGUAGE_CODES)[:38])


def model_languages(model):
    options = getattr(model, "translation_config", {}) or {}
    identity = f"{getattr(model, 'model_id', '')} {getattr(model, 'model_path', '')}".lower()
    profile = options.get("profile", "hy-mt3" if "hy-mt3" in identity else "hy-mt2")
    return options.get("languages", sorted(LANGUAGE_CODES) if profile == "hy-mt3" else LANGUAGES)


def translation_capabilities(model):
    options = getattr(model, "translation_config", {}) or {}
    raw = model.loaded and not isinstance(model.engine.predictor, GeneratorLM)
    return {
        "prompt_style": options.get("prompt_style", "raw" if raw else "instruction"),
        "languages": model_languages(model),
        "codes": {name: LANGUAGE_CODES.get(name) for name in model_languages(model)},
        "source": options.get("source_language", "auto"),
        "target": options.get("target_language", "French"),
        "preferred": bool(options),
        "available": not raw or bool(options.get("source_language") and options.get("target_language")),
    }


class TranslationRoutes:
    """The document translation workspace."""

    def __init__(self, server, workspace):
        self.server = server
        self.workspace = workspace

    async def translate(self, request: TranslationRequest):
        model = require_model(self.server, request.model)
        if is_audio_model(model):
            raise HTTPException(422, "Select a text model for translation.")
        document = self._document(request)
        return StreamingResponse(
            self._events(model, request, document),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @staticmethod
    def _document(request: TranslationRequest):
        """Split the request payload into segments, or refuse it."""
        if request.source == request.target:
            raise HTTPException(422, "Choose different source and target languages")
        try:
            return Document(request.text, request.format)
        except (ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @staticmethod
    def _require_prompt_style(caps, request: TranslationRequest):
        """Return whether the model expects a raw prompt, refusing a mismatch."""
        if request.target not in caps["languages"] or (
            request.source != "auto" and request.source not in caps["languages"]
        ):
            raise ValueError("The selected language is not configured for this model")
        raw = caps["prompt_style"] == "raw"
        if not raw:
            return False
        if not caps["available"]:
            raise ValueError("Configure source_language and target_language for this native model")
        if request.source != caps["source"] or request.target != caps["target"]:
            raise ValueError("This native model has a fixed language direction; use its configured pair")
        if request.glossary or request.context.strip() or request.tone != "default":
            raise ValueError("Glossary, context and tone require an instruction-based translation model")
        return True

    @staticmethod
    def _settings(model, request: TranslationRequest, raw):
        """Map the request onto decoding settings, keeping native models literal."""
        return dict(
            max_length=request.max_tokens,
            min_length=0,
            max_length_ratio=0,
            n_best=1,
            batch_size=1,
            beam_size=getattr(model.engine.config, "beam_size", 1) if raw else 1,
            report_time=True,
            self_speculative_decoding=False,
            top_k=20 if request.alternative else 1,
            top_p=0.6 if request.alternative else 0.0,
            temperature=0.7 if request.alternative else 1.0,
        )

    @staticmethod
    def _checked_value(request: TranslationRequest, index, segment, value):
        """Strip a translated segment and verify it kept the source structure."""
        value = value.strip()
        check_placeholders(segment.text, value, index + 1)
        if request.format in ("srt", "vtt") and len(value.splitlines()) != len(segment.text.splitlines()):
            raise ValueError(f"Segment {index + 1} changed subtitle line count. Review or shorten the cue.")
        return value

    async def _events(self, model, request: TranslationRequest, document):
        """Stream one translation job, segment by segment."""
        started = perf_counter()
        async with self.workspace.track(request.model, "translate") as row:
            cancel = row["cancel"]
            yield event("start", request_id=row["id"], segments=len(document.segments))
            try:
                async with self.workspace.lock:
                    if not cancel.is_set():
                        row["status"] = "preparing"
                        await self.workspace.prepare(request.model, model, row, speculation="off")
                    raw = self._require_prompt_style(translation_capabilities(model), request)
                    outputs, token_count, prompt_count, decode_seconds, decode_tokens = [], 0, 0, 0, 0
                    first_token = None
                    incomplete = False
                    for i, segment in enumerate(document.segments):
                        if cancel.is_set():
                            break
                        row["status"] = "preparing"
                        yield event("progress", segment=i, total=len(document.segments))
                        prompt = (
                            segment.text
                            if raw
                            else model.apply_chat_template(
                                [{"role": "user", "content": translation_prompt(request, segment.text)}]
                            )
                        )
                        value = ""
                        async for item in self.workspace.generate(
                            model, prompt, self._settings(model, request, raw), cancel, row, is_chat_prompt=not raw
                        ):
                            if item["type"] == "stats":
                                stats = item["stats"]
                            elif item["kind"] == "text":
                                if first_token is None:
                                    first_token = perf_counter() - started
                                value += item["text"]
                                yield event("delta", segment=i, text=value)
                        prompt_count += stats.get("prompt_tokens", 0)
                        if stats.get("output_tokens") is None:
                            token_count = None
                        elif token_count is not None:
                            token_count += stats["output_tokens"]
                        decode_seconds += stats.get("decode_seconds") or 0
                        decode_tokens += stats.get("decode_tokens") or 0
                        if cancel.is_set():
                            break
                        if stats["finish_reason"] == "length":
                            incomplete = True
                            yield event(
                                "warning",
                                message="Output limit reached. This segment is incomplete; increase the limit.",
                            )
                            break
                        value = self._checked_value(request, i, segment, value)
                        document.outputs[i] = value
                        outputs.append(dict(source=segment.text, target=value))
                        yield event("segment", segment=i, text=value, document=document.render())
                    complete = len(outputs) == len(document.segments)
                    status = "cancelled" if cancel.is_set() else "complete" if complete else "incomplete"
                    stats = dict(
                        output_tokens=token_count,
                        prompt_tokens=prompt_count,
                        decode_tokens_per_second=decode_tokens / decode_seconds if decode_seconds else None,
                        first_token_seconds=first_token,
                        request_seconds=perf_counter() - started,
                        mtp_active=False,
                        cancelled=cancel.is_set(),
                        completed_segments=len(outputs),
                        total_segments=len(document.segments),
                        incomplete=incomplete or not complete,
                    )
                    row.update(stats, status=status)
                    yield event("done", stats=stats, text=document.render(), segments=outputs, complete=complete)
            except Exception as exc:
                row["status"] = "error"
                yield event("error", message=str(exc), text=document.render(), complete=False)


def register_translation(app, server, workspace):
    routes = TranslationRoutes(server, workspace)
    app.post("/ui/translate")(routes.translate)
