"""Split and reconstruct text, JSON and subtitle documents without invoking a model."""

from dataclasses import dataclass
import json
import re

_CUE_TIME = r"(?:(\d{2,}):)?([0-5]\d):([0-5]\d)[.,](\d{3})"
_CUE_RANGE = re.compile(rf"{_CUE_TIME}\s+-->\s+{_CUE_TIME}(?:\s+.*)?")


def _milliseconds(hours, minutes, seconds, millis):
    return ((int(hours or 0) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis)


@dataclass
class Segment:
    start: int
    end: int
    text: str
    json_string: bool = False


class Document:
    """Keep separators, JSON keys and subtitle metadata outside model generation."""

    def __init__(self, text, format, *, max_segments=200):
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
        if max_segments is not None and len(self.segments) > max_segments:
            raise ValueError(f"This document exceeds {max_segments} segments; split it into smaller files")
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
        if self.format == "vtt" and not re.match(r"^\ufeff?WEBVTT(?:\s|$)", text):
            raise ValueError("A WebVTT file must start with WEBVTT")
        for block in re.finditer(r"[^\r\n]+(?:\r?\n(?!\r?\n)[^\r\n]+)*", text):
            lines = list(re.finditer(r"[^\r\n]+", block.group()))
            if self.format == "vtt" and re.match(r"^(?:\ufeff?WEBVTT|NOTE|STYLE|REGION)(?:\s|$)", lines[0].group()):
                continue
            times = [i for i, line in enumerate(lines) if "-->" in line.group()]
            if not times:
                raise ValueError("A subtitle cue is missing its timestamp")
            i = times[0]
            timing = _CUE_RANGE.fullmatch(lines[i].group())
            if not timing:
                raise ValueError("Invalid subtitle timestamp")
            fields = timing.groups()
            if _milliseconds(*fields[4:]) <= _milliseconds(*fields[:4]):
                raise ValueError("Subtitle end must be after start")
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
