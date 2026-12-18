"""Incremental scanning of streamed model output.

The chat and Responses endpoints both split a token stream into plain text,
reasoning and complete tool blocks, and neither may forward half a tag or
half-written tool arguments. The scanning loop lives here once: the two
protocols differ only in policy, which subclasses express with three hooks.

``think_tags()``
    Which reasoning markers this protocol watches for. The chat API only looks
    for the marker that would flip the current state; the Responses API watches
    both, so a stray closing marker cannot leak into the text.

``emit_reasoning``
    Whether reasoning text is forwarded (chat: yes, as separate events) or
    swallowed (Responses: the reasoning is not part of the answer).

``strict_final``
    What to do with an unterminated reasoning or tool block. Responses refuses
    the request, because executing half-written tool arguments is worse than an
    error; the chat API degrades the buffered content to text and returns it.

Kinds yielded by :meth:`IncrementalScanner.feed` are ``text``, ``reasoning`` and
``tool``; callers map them onto their own event schema.
"""

from eole.constants import DefaultTokens

_THINK_OPEN = "<" + "think>"
_THINK_CLOSE = "<" + "/think>"
_TOOL_OPENERS = ("<tool_call>", "<tool_use")
_TOOL_END = {"<tool_call>": "</tool_call>", "<tool_use": "</tool_use>"}


class IncrementalScanner:
    """Split streamed model output into text, reasoning and complete tool blocks."""

    emit_reasoning = True
    strict_final = False

    def __init__(self, thinking=False, parse_tools=False):
        self.pending = ""
        self.thinking = thinking
        self.parse_tools = parse_tools
        self.tool = ""
        self.tool_end = None
        self.tool_was_thinking = False

    # -- policy hooks -----------------------------------------------------
    def think_tags(self):
        raise NotImplementedError

    # -- scanning ---------------------------------------------------------
    def _tags(self):
        tags = list(self.think_tags())
        tags.append(DefaultTokens.SEP)
        if self.parse_tools:
            tags.extend(_TOOL_OPENERS)
        return tags

    def _kind(self):
        return "reasoning" if self.thinking else "text"

    def _record(self, result, kind, value):
        if value and not (kind == "reasoning" and not self.emit_reasoning):
            result.append((kind, value))

    def feed(self, chunk, final=False):
        self.pending += chunk
        result = []

        while self.pending:
            # The tag set depends on the state (an alternating policy watches only
            # the marker that would flip it), so it is recomputed after each change.
            tags = self._tags()
            if self.tool_end:
                end = self.pending.find(self.tool_end)
                if end < 0:
                    if final and not self.strict_final:
                        buffered = (self.tool + self.pending).replace(DefaultTokens.SEP, "\n")
                        self._record(result, "reasoning" if self.tool_was_thinking else "text", buffered)
                        self.pending, self.tool, self.tool_end = "", "", None
                        break
                    keep = len(self.tool_end) - 1
                    self.tool += self.pending[:-keep] if keep else self.pending
                    self.pending = self.pending[-keep:] if keep else ""
                    break
                end += len(self.tool_end)
                complete = (self.tool + self.pending[:end]).replace(DefaultTokens.SEP, "\n")
                self._record(result, "tool", complete)
                self.pending = self.pending[end:]
                self.tool = ""
                self.tool_end = None
                continue

            found = [(self.pending.find(tag), tag) for tag in tags if tag in self.pending]
            if found:
                position, tag = min(found)
                self._record(result, self._kind(), self.pending[:position])
                self.pending = self.pending[position + len(tag) :]
                if tag == _THINK_OPEN:
                    self.thinking = True
                elif tag == _THINK_CLOSE:
                    self.thinking = False
                elif tag in _TOOL_OPENERS:
                    self.tool = tag
                    self.tool_end = _TOOL_END[tag]
                    self.tool_was_thinking = self.thinking
                else:
                    self._record(result, self._kind(), "\n")
                continue

            keep = 0
            if not final:
                max_tag_length = max(map(len, tags))
                for size in range(1, min(len(self.pending), max_tag_length) + 1):
                    if any(tag.startswith(self.pending[-size:]) for tag in tags):
                        keep = size
            self._record(result, self._kind(), self.pending[:-keep] if keep else self.pending)
            self.pending = self.pending[-keep:] if keep else ""
            break

        if final and self.strict_final:
            if self.thinking:
                raise ValueError("Model output ended inside a reasoning block")
            if self.tool_end:
                raise ValueError("Model output ended inside a tool call; refusing to execute incomplete arguments")
        return result
