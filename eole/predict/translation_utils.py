"""Shared translation input validation and instruction formatting."""

from collections import Counter
import json
import re

from pydantic import BaseModel, Field

PLACEHOLDER = re.compile(r"\{\{[^{}\n]+\}\}|\$\{[^{}\n]+\}|%(?:\d+\$)?[sdf]|</?[A-Za-z][^<>]*>")


def check_placeholders(source, translation, segment):
    if Counter(PLACEHOLDER.findall(source)) != Counter(PLACEHOLDER.findall(translation)):
        raise ValueError(f"Segment {segment} changed a placeholder or tag. Review it before exporting.")


class Term(BaseModel):
    source: str = Field(min_length=1, max_length=200)
    target: str = Field(min_length=1, max_length=200)


class TranslationRequest(BaseModel):
    model: str
    text: str = Field(min_length=1, max_length=80000)
    source: str = Field(default="auto", min_length=1, max_length=80)
    target: str = Field(default="French", min_length=1, max_length=80)
    format: str = Field(default="text", pattern="^(text|markdown|srt|vtt|json)$")
    tone: str = Field(default="default", pattern="^(default|formal|informal)$")
    context: str = Field(default="", max_length=4000)
    glossary: list[Term] = Field(default_factory=list, max_length=100)
    max_tokens: int = Field(default=4096, ge=1, le=32768)
    alternative: bool = False


def translation_prompt(request, text):
    parts = []
    if request.glossary:
        parts.append(
            "Reference the following translations:\n"
            + "\n".join(
                f"{json.dumps(term.source, ensure_ascii=False)} translates to "
                f"{json.dumps(term.target, ensure_ascii=False)}"
                for term in request.glossary
            )
        )
    if request.context.strip():
        parts.append("[Background Information]\n" + request.context)
    if request.source != "auto":
        parts.append(f"The source language is {request.source}.")
    if request.tone != "default":
        parts.append(f"The translation style must conform to a {request.tone} tone.")
    if request.format == "markdown":
        parts.append("Preserve Markdown formatting, code, numbers, and URLs.")
    if PLACEHOLDER.search(text):
        parts.append("Preserve placeholders and inline tags exactly, without translating them.")
    if request.format in ("srt", "vtt"):
        parts.append("Preserve the number of subtitle text lines and all inline tags.")
    # Keep the documented Hy-MT2 instruction immediately adjacent to the source.
    # Appending extra instructions here can cause the model to translate them.
    parts.append(
        f"Translate the following text into {request.target}. "
        "Note that you should only output the translated result without any additional explanation:\n" + text
    )
    return "\n\n".join(parts)
