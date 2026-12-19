"""Serialize API inference with workspace model switching when requested."""

from fastapi.responses import JSONResponse


def needs_model_lock(server):
    """The legacy API also evicts other loaded models on a model switch."""
    policy = getattr(server, "model_policy", None)
    return policy == "single" or (policy is None and len(getattr(server, "models", {})) > 1)


class ModelLifecycleMiddleware:
    """Hold the model lease until the entire streaming response has drained.

    Workspace jobs acquire this same lock themselves, after publishing their
    cancellable queued request. State, cancellation and static assets stay live.
    """

    def __init__(self, app, server):
        self.app = app
        self.server = server

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "").rstrip("/")
        api_path = path.removeprefix("/anthropic") if path.startswith("/anthropic/v1/") else path
        guarded = api_path in ("/infer", "/unload_model", "/openai/chat/completions") or (
            api_path.startswith("/v1/") and api_path != "/v1/models"
        )
        generation_path = api_path in {
            "/infer",
            "/openai/chat/completions",
            "/v1/chat/completions",
            "/v1/messages",
        } or path.startswith("/ui/")
        if scope["type"] == "http" and scope.get("method") == "POST" and generation_path:
            continuous = any(
                getattr(model, "continuous_config", None) is not None
                or getattr(getattr(model, "engine", None), "continuous", None) is not None
                for model in getattr(self.server, "models", {}).values()
            )
            if continuous:
                response = JSONResponse(
                    status_code=409,
                    content={
                        "error": {
                            "type": "invalid_request_error",
                            "code": "continuous_responses_only",
                            "message": "This continuous-mode server supports generation through /v1/responses only",
                        }
                    },
                )
                await response(scope, receive, send)
                return
        if scope["type"] == "http" and needs_model_lock(self.server) and guarded:
            async with self.server.model_lock:
                await self.app(scope, receive, send)
        else:
            await self.app(scope, receive, send)
