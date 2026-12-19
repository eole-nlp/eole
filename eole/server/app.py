"""FastAPI application construction and native Eole routes."""

from typing import List, Union
from contextlib import asynccontextmanager

from fastapi import FastAPI, Body, HTTPException, Response, status
from pydantic import BaseModel, Field, model_validator

import eole
from eole.config.inference import DecodingConfig
from eole.constants import DefaultTokens
from eole.server.ui import register_ui
from eole.server.model import Server, require_model
from eole.server.lifecycle import ModelLifecycleMiddleware
from eole.server.traffic import TrafficMiddleware
from eole.server.openai_chat import register_openai_chat
from eole.server.anthropic import register_anthropic
from eole.server.responses import register_responses

STATUS_OK = "ok"
STATUS_ERROR = "error"


class TextRequest(DecodingConfig):
    """
    Standard text "completion" request
    (as well as encoder/decoder models e.g. translation).
    """

    model: int | str = Field(description="Model identifier from server configuration.")
    inputs: Union[str, List[str]] = Field(
        description="List of inputs to run inference on. "
        "A single string will be automatically cast to a single item list."
    )

    class Config:
        json_schema_extra = {
            "example": {
                "model": "llama3-8b-instruct",
                "inputs": "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a funny guy.<|eot_id|><|start_header_id|>user<|end_header_id|>Tell me a joke :)<|eot_id|><|start_header_id|>assistant<|end_header_id|>",  # noqa: E501
            }
        }


class TextResponse(BaseModel):
    """
    Response of TextRequest.
    """

    predictions: List[List[str]] = Field(description="List of prediction(s) for each input(s).")
    scores: List[List[float]] = Field(description="Pred scores from the model for each prediction.")

    class Config:
        json_schema_extra = {
            "example": {
                "predictions": [
                    [
                        "\n\nHere's one:\n\nWhy couldn't the bicycle stand up by itself?\n\n(wait for it...)\n\nBecause it was two-tired!\n\nHope that made you laugh!"  # noqa: E501
                    ]
                ],
                "scores": [[-0.040771484375]],
            }
        }

    @model_validator(mode="after")
    def _validate_response(self):
        """
        Automatically apply some formatting to the provided text response.
        This logic might be moved elsewhere at some point.
        """
        self.predictions = [[pred.replace(DefaultTokens.SEP, "\n") for pred in preds] for preds in self.predictions]
        return self


class ChatRequest(DecodingConfig):
    """
    Request format for chat-based interactions.
    """

    model: int | str = Field(description="Model identifier from server configuration.")
    messages: List[dict] = Field(description="List of message dictionaries with 'role' and 'content' keys.")

    class Config:
        json_schema_extra = {
            "example": {
                "model": "llama3-8b-instruct",
                "messages": [
                    {"role": "system", "content": "You are a funny guy."},
                    {"role": "user", "content": "Tell me a joke :)"},
                ],
            }
        }


# TODO: specific response model for chat mode?
# class ChatResponse(BaseModel):
#     choices: List[dict]


def create_app(config_file):
    """
    Create and configure the FastAPI application.
    """
    server = Server()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            server.traffic.stopping = True
            for model_id in server.models:
                await server.unload_model(model_id)

    app = FastAPI(
        lifespan=lifespan,
        title="Eole Inference Server",
        version=eole.__version__,
        summary="A simple inference server to expose various models.",
        description="",  # TODO
    )

    server.start(config_file)
    app.add_middleware(ModelLifecycleMiddleware, server=server)
    app.add_middleware(TrafficMiddleware, server=server)
    if server.traffic.options.metrics:
        app.get("/metrics", response_class=Response)(AppRoutes(server).metrics)

    register_ui(app, server)

    register_app_routes(app, server)

    register_openai_chat(app, server)
    register_anthropic(app, server)
    register_responses(app, server)
    return app


class AppRoutes:
    """The app's own routes for models, health, readiness, and native inference."""

    def __init__(self, server):
        self.server = server

    def models(self):
        """
        Return available models currently exposed.
        """
        models = self.server.available_models()
        out = {"models": models}
        return out

    async def unload_model(self, model_id):
        """
        Unload a specific model.
        """
        require_model(self.server, model_id)
        if self.server.traffic.active:
            raise HTTPException(409, "Drain active inference requests before unloading")
        await self.server.unload_model(model_id)

    def health(self):
        """
        Health check endpoint.
        """
        out = {}
        out["status"] = STATUS_OK
        return out

    async def metrics(self):
        return self.server.traffic.metrics(self.server.models)

    async def ready(self, response: Response):
        """Report whether required models are available to serve requests."""
        ready, models = self.server.readiness()
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "ready" if ready else "not_ready", "models": models}

    async def infer(
        self,
        request: Union[TextRequest, ChatRequest] = Body(
            openapi_examples={
                "text_request": {
                    "summary": "Text Request Example",
                    "description": "A sample text request",
                    "value": TextRequest.Config.json_schema_extra["example"],
                },
                "chat_request": {
                    "summary": "Chat Request Example",
                    "description": "A sample chat request",
                    "value": ChatRequest.Config.json_schema_extra["example"],
                },
            },
        ),
    ):
        """
        Run inference on the given input.
        """
        if isinstance(request, TextRequest):
            inputs = request.inputs if isinstance(request.inputs, list) else [request.inputs]
        else:  # ChatRequest
            inputs = request.messages
        model_id = request.model
        require_model(self.server, model_id)
        # automatically grab anything that is not model/inputs
        # (we could probably rely on pydantic model once properly implemented)
        non_settings_keys = ["inputs", "messages", "model"]
        settings = {k: v for k, v in request.model_dump().items() if k not in non_settings_keys}

        await self.server.maybe_load_model(model_id)
        scores, preds = await self.server.models[model_id].infer_async(
            inputs,
            settings=settings,
            is_chat=isinstance(request, ChatRequest),
        )
        response = {"predictions": preds, "scores": scores}
        return response


def register_app_routes(app, server):
    """Wire the app's own routes onto *app*."""
    routes = AppRoutes(server)
    app.get("/models")(routes.models)
    app.post("/unload_model")(routes.unload_model)
    app.get("/health")(routes.health)
    app.get("/ready", responses={503: {"description": "Required inference resources are unavailable"}})(routes.ready)
    app.post("/infer", response_model=TextResponse)(routes.infer)
