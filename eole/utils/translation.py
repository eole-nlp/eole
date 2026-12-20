"""Shared translation input validation and instruction formatting."""

from collections import Counter
from dataclasses import dataclass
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


@dataclass
class Segment:
    start: int
    end: int
    text: str
    json_string: bool = False


class Document:
    """Keep separators, JSON keys and subtitle metadata outside model generation."""

    def __init__(self, text, format):
        self.text = text
        self.segments = []
        self.format = format
        if format == "json":
            self._parse_json()
        elif format in ("srt", "vtt"):
            self._parse_subtitles()
        else:
            self._parse_text()
        if not self.segments:
            raise ValueError("There is no translatable text")
        if len(self.segments) > 200:
            raise ValueError("This document exceeds 200 segments; split it into smaller files")
        self.outputs = {}

    @staticmethod
    def _reject_json_constant(value):
        raise ValueError(f"Invalid JSON number: {value}")

    def _parse_json(self):
        """Translate the string values only, keeping keys and structure untouched."""
        json.loads(self.text, parse_constant=self._reject_json_constant)
        for match in re.finditer(r'"(?:[^"\\]|\\.)*"', self.text):
            if self.text[match.end() :].lstrip().startswith(":"):
                continue
            value = json.loads(match.group())
            if value.strip():
                self.segments.append(Segment(match.start(), match.end(), value, True))

    def _parse_subtitles(self):
        """Keep the timing lines and cue numbers out of the model generation."""
        text = self.text
        if self.format == "vtt" and not text.lstrip("\ufeff").startswith("WEBVTT"):
            raise ValueError("A WebVTT file must start with WEBVTT")
        for block in re.finditer(r"[^\r\n]+(?:\r?\n(?!\r?\n)[^\r\n]+)*", text):
            lines = list(re.finditer(r"[^\r\n]+", block.group()))
            if self.format == "vtt" and re.match(r"^(?:WEBVTT|NOTE|STYLE|REGION)(?:\s|$)", lines[0].group()):
                continue
            times = [i for i, line in enumerate(lines) if "-->" in line.group()]
            if not times:
                raise ValueError("A subtitle cue is missing its timestamp")
            i = times[0]
            if not re.match(r"(?:\d{2}:)?\d{2}:\d{2}[.,]\d{3}\s+-->\s+", lines[i].group()):
                raise ValueError("Invalid subtitle timestamp")
            if i + 1 < len(lines):
                start = block.start() + lines[i + 1].start()
                end = block.start() + lines[-1].end()
                self.segments.append(Segment(start, end, text[start:end]))
        if not self.segments:
            raise ValueError("No subtitle cues found")

    def _parse_text(self):
        """Split paragraphs, bounding each segment so it fits a single prompt."""
        for match in re.finditer(r"\S[\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)", self.text):
            end = match.start() + len(match.group().rstrip())
            self._append_text_span(match.start(), end)

    def _append_text_span(self, start, end):
        """Append one text span, splitting it when it is too long for a prompt."""
        text = self.text
        # Bound prompt sizes without cutting through words. Preserve the
        # original inter-segment whitespace in the document skeleton.
        while end - start > 2400:
            split = text.rfind(" ", start + 1000, start + 2400)
            next_start = split + 1
            if split < 0:
                punctuation = list(re.finditer(r"[。！？；]", text[start + 1000 : start + 2400]))
                if punctuation:
                    split = start + 1000 + punctuation[-1].end()
                elif re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text[start : start + 2400]):
                    split = start + 2400  # CJK text need not contain word spaces.
                else:
                    raise ValueError("A text span is too long to split safely")
                next_start = split
            self.segments.append(Segment(start, split, text[start:split]))
            start = next_start
        if start < end:
            self.segments.append(Segment(start, end, text[start:end]))

    def render(self):
        result, cursor = [], 0
        for i, segment in enumerate(self.segments):
            result.append(self.text[cursor : segment.start])
            value = self.outputs.get(i)
            if value is None:
                result.append(self.text[segment.start : segment.end])
            else:
                if self.format in ("srt", "vtt") and "\r\n" in self.text:
                    value = value.replace("\r\n", "\n").replace("\n", "\r\n")
                result.append(json.dumps(value, ensure_ascii=False) if segment.json_string else value)
            cursor = segment.end
        return "".join(result) + self.text[cursor:]
