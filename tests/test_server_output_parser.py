"""The chat and Responses endpoints share one scanner with different policies.

Both stream model output and must never forward half a tag or half-written tool
arguments. The scanning loop is shared; what differs is deliberate, and pinned
here so it stays visible: the chat API degrades an unterminated block to text,
the Responses API refuses the request.
"""

import unittest

from eole.server.openai_chat import _OpenAIStreamParser
from eole.server.output_parser import IncrementalScanner
from eole.server.responses import OutputParser

THINK_OPEN = "<" + "think>"
THINK_CLOSE = "</" + "think>"
TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
PARTIAL_TOOL = TOOL_OPEN + '{"name":"add","arguments":{"a":1'


class ScannerPolicyTests(unittest.TestCase):
    def test_both_protocols_use_the_shared_scanner(self):
        self.assertIsInstance(_OpenAIStreamParser(), IncrementalScanner)
        self.assertIsInstance(OutputParser(), IncrementalScanner)

    def test_chat_constructor_keeps_parse_tools_as_its_first_argument(self):
        """The scanner takes `thinking` first; the chat parser always took tools first."""

        parser = _OpenAIStreamParser(True)
        self.assertTrue(parser.parse_tools)
        self.assertFalse(parser.thinking)
        self.assertEqual(
            parser.feed(TOOL_OPEN + '{"name":"add"}' + TOOL_CLOSE, final=True),
            [("tool", TOOL_OPEN + '{"name":"add"}' + TOOL_CLOSE)],
        )

        thinking_parser = _OpenAIStreamParser(False, True)
        self.assertFalse(thinking_parser.parse_tools)
        self.assertTrue(thinking_parser.thinking)

    def test_chat_degrades_an_unterminated_tool_block_to_text(self):
        parser = _OpenAIStreamParser(parse_tools=True)

        self.assertEqual(parser.feed(PARTIAL_TOOL), [])
        self.assertEqual(parser.feed("", final=True), [("text", PARTIAL_TOOL)])

    def test_responses_refuses_an_unterminated_tool_block(self):
        parser = OutputParser()

        self.assertEqual(parser.feed(PARTIAL_TOOL), [])
        with self.assertRaisesRegex(ValueError, "incomplete arguments"):
            parser.feed("", final=True)

    def test_responses_refuses_an_unterminated_reasoning_block(self):
        parser = OutputParser()

        with self.assertRaisesRegex(ValueError, "reasoning block"):
            parser.feed(THINK_OPEN + "thinking out loud", final=True)

    def test_chat_forwards_reasoning_while_responses_hides_it(self):
        raw = THINK_OPEN + "hidden" + THINK_CLOSE + "visible"

        chat = _OpenAIStreamParser()
        kinds = [kind for kind, _ in chat.feed(raw, final=True)]
        self.assertIn("reasoning", kinds)

        responses = OutputParser()
        self.assertEqual([value for _, value in responses.feed(raw, final=True)], ["visible"])

    def test_a_tool_block_split_across_chunks_is_assembled_once(self):
        raw = TOOL_OPEN + '{"name":"add"}' + TOOL_CLOSE
        for size in range(1, len(raw) + 1):
            with self.subTest(size=size):
                parser = OutputParser()
                parts = []
                for offset in range(0, len(raw), size):
                    parts.extend(parser.feed(raw[offset : offset + size]))
                parts.extend(parser.feed("", final=True))
                self.assertEqual(parts, [("tool", raw)])


if __name__ == "__main__":
    unittest.main()
