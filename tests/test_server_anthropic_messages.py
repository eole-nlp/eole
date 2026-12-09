"""Anthropic request conversion must handle Claude Code message layouts."""

import unittest
from types import SimpleNamespace

from fastapi import FastAPI

from eole.server.anthropic import (
    AnthropicMessagesRequest,
    AnthropicRoutes,
    _anthropic_messages_to_openai,
    register_anthropic,
)


class TestServerAnthropicMessages(unittest.TestCase):
    def test_request_accepts_system_role_in_messages(self):
        request = AnthropicMessagesRequest(
            model="test",
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "Keep the answer short."},
            ],
        )

        self.assertEqual(request.messages[1].role, "system")

    def test_combines_top_level_and_message_system_content(self):
        request = AnthropicMessagesRequest(
            model="test",
            system=[{"type": "text", "text": "Top-level instructions."}],
            messages=[
                {"role": "user", "content": "First question"},
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "Mid-conversation instructions.",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Second question"},
            ],
        )

        converted = _anthropic_messages_to_openai(request.messages, request.system)

        self.assertEqual(
            converted,
            [
                {
                    "role": "system",
                    "content": "Top-level instructions.\nMid-conversation instructions.",
                },
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Second question"},
            ],
        )

    def test_system_only_content_becomes_leading_message(self):
        converted = _anthropic_messages_to_openai(
            [
                {"role": "user", "content": "Question"},
                {"role": "system", "content": "Late instructions"},
            ]
        )

        self.assertEqual(
            converted,
            [
                {"role": "system", "content": "Late instructions"},
                {"role": "user", "content": "Question"},
            ],
        )


class TestAnthropicRouteWiring(unittest.TestCase):
    def test_every_route_points_at_an_importable_method(self):
        """Not closures inside register_anthropic()."""

        app = FastAPI()
        register_anthropic(app, SimpleNamespace(models={}))
        endpoints = {
            route.path: route.endpoint
            for route in app.routes
            if hasattr(route, "endpoint") and "/messages" in route.path
        }
        self.assertEqual(
            set(endpoints),
            {
                "/v1/messages",
                "/anthropic/v1/messages",
                "/v1/messages/count_tokens",
                "/anthropic/v1/messages/count_tokens",
            },
        )
        for endpoint in endpoints.values():
            self.assertNotIn("<locals>", endpoint.__qualname__)
            self.assertIsInstance(endpoint.__self__, AnthropicRoutes)

    def test_model_routes_share_the_class(self):
        app = FastAPI()
        register_anthropic(app, SimpleNamespace(models={}))
        models = [
            route.endpoint
            for route in app.routes
            if getattr(route, "path", "") in ("/v1/models", "/anthropic/v1/models")
        ]

        self.assertEqual(len(models), 2)
        self.assertTrue(all(isinstance(endpoint.__self__, AnthropicRoutes) for endpoint in models))


if __name__ == "__main__":
    unittest.main()
