"""OpenAI Chat Completions request types, conversion, and routes."""

from contextlib import aclosing
import json
import time
import uuid
from typing import Any, List, Union, Optional, Literal

from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from eole.utils.logging import logger
from eole.server.streaming import inference_stream
from eole.server.traffic import error_response
from eole.server.tool_parsing import _coerce_tool_inputs_from_schema, _parse_anthropic_response_content
from eole.server.utils import _log_json_payload, estimate_tokens
from eole.server.output_parser import _THINK_CLOSE, _THINK_OPEN, IncrementalScanner


class OpenAIFunctionCall(BaseModel):
    name: str
    arguments: Union[str, dict] = "{}"


class OpenAIToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: OpenAIFunctionCall


class OpenAIMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    # Per the OpenAI API spec, content can be a string, an array of content
    # parts (multimodal), or null (when the message only carries tool_calls).
    content: Optional[Union[str, List[Any]]] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[OpenAIToolCall]] = None
    reasoning_content: Optional[str] = None


class OpenAIChatRequest(BaseModel):
    # Keep extra controls for strict continuous-mode validation. Ordinary
    # chat continues to map only the fields it supports.
    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "model": "llama3-8b-instruct",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Hello!"},
                ],
                "temperature": 0.7,
                "max_tokens": 100,
            }
        },
    )

    model: str
    messages: List[OpenAIMessage]
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 0.95
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    logit_bias: Optional[dict] = None
    user: Optional[str] = None
    tools: Optional[List[dict]] = None
    tool_choice: Optional[Union[str, dict]] = None
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    chat_template_kwargs: Optional[dict] = None


class OpenAIUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class OpenAIChoice(BaseModel):
    index: int
    message: OpenAIMessage
    finish_reason: Literal["stop", "length", "content_filter", "null", "tool_calls"]


class OpenAIChatResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: List[OpenAIChoice]
    usage: OpenAIUsage

    class Config:
        json_schema_extra = {
            "example": {
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "llama3-8b-instruct",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello! How can I assist you today?"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            }
        }


class OpenAIStreamDelta(BaseModel):
    """Delta object inside a streaming chunk choice."""

    role: Optional[Literal["assistant"]] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[dict]] = None


class OpenAIStreamChoice(BaseModel):
    """Choice object inside a streaming chunk."""

    index: int
    delta: OpenAIStreamDelta
    finish_reason: Optional[Literal["stop", "length", "tool_calls"]] = None


class OpenAIStreamChunk(BaseModel):
    """A single Server-Sent Events chunk in OpenAI streaming format."""

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: List[OpenAIStreamChoice]


def _parse_openai_response_content(text: str, tools=None):
    """Convert model-emitted tool XML into OpenAI message fields."""
    if not tools:
        return text or None, [], "stop"
    content_blocks, _ = _parse_anthropic_response_content(text)
    _coerce_tool_inputs_from_schema(content_blocks, tools)
    allowed_names = {tool.get("function", tool).get("name") for tool in tools}

    text_parts = []
    tool_calls = []
    for block in content_blocks:
        if block.get("type") == "text":
            if block.get("text", "").strip():
                text_parts.append(block["text"])
        elif block.get("type") == "tool_use" and block.get("name") in allowed_names:
            tool_id = block.get("id", f"toolu_{uuid.uuid4().hex[:8]}")
            if tool_id.startswith("toolu_"):
                tool_id = "call_" + tool_id.removeprefix("toolu_")
            tool_calls.append(
                OpenAIToolCall(
                    id=tool_id,
                    function=OpenAIFunctionCall(
                        name=block["name"],
                        arguments=json.dumps(block.get("input", {}), ensure_ascii=False, separators=(",", ":")),
                    ),
                )
            )
        elif block.get("type") == "tool_use":
            text_parts.append(f"Tool call to unavailable function '{block.get('name', '')}'.")

    content = "\n".join(text_parts) if text_parts else None
    return content, tool_calls, "tool_calls" if tool_calls else "stop"


class _OpenAIStreamParser(IncrementalScanner):
    """Chat policy: watch the marker that flips the state, forward reasoning."""

    def __init__(self, parse_tools=False, thinking=False):
        super().__init__(thinking=thinking, parse_tools=parse_tools)

    def think_tags(self):
        return (_THINK_CLOSE if self.thinking else _THINK_OPEN,)


def _parse_openai_complete_response(text: str, tools=None, thinking=False):
    """Split a complete response while preserving reasoning separately."""
    parser = _OpenAIStreamParser(parse_tools=bool(tools), thinking=thinking)
    content_parts = []
    reasoning_parts = []
    tool_calls = []
    for kind, value in parser.feed(text, final=True):
        if kind == "text":
            content_parts.append(value)
        elif kind == "reasoning":
            reasoning_parts.append(value)
        else:
            tool_content, calls, _ = _parse_openai_response_content(value, tools)
            if tool_content:
                content_parts.append(tool_content)
            tool_calls.extend(calls)
    content = "".join(content_parts).strip() or None
    reasoning = "".join(reasoning_parts).strip() or None
    return content, reasoning, tool_calls, "tool_calls" if tool_calls else "stop"


def _chat_prompt_opens_thinking(chat_input: str) -> bool:
    """Return whether generation begins inside a template-provided think block."""
    return chat_input.rstrip().endswith("<think>")


def _openai_thinking_enabled(request: OpenAIChatRequest) -> bool:
    """Resolve Pi and other OpenAI-compatible thinking controls."""
    if request.enable_thinking is not None:
        return request.enable_thinking
    template_value = (request.chat_template_kwargs or {}).get("enable_thinking")
    if isinstance(template_value, bool):
        return template_value
    return request.reasoning_effort not in (None, "none", "off")


def _openai_reasoning_effort(request: OpenAIChatRequest) -> Optional[str]:
    """Resolve the reasoning effort forwarded to the model chat template."""
    if request.reasoning_effort is not None:
        return request.reasoning_effort
    template_value = (request.chat_template_kwargs or {}).get("reasoning_effort")
    return template_value if isinstance(template_value, str) else None


def _openai_messages_for_template(messages: List[OpenAIMessage]) -> list:
    """Preserve OpenAI tool history and decode function arguments for Jinja."""
    rendered = []
    for message in messages:
        item = message.model_dump(exclude_none=True)
        valid_tool_calls = []
        malformed_tool_calls = []
        for tool_call in item.get("tool_calls", []):
            arguments = tool_call["function"].get("arguments", {})
            if isinstance(arguments, str):
                try:
                    tool_call["function"]["arguments"] = json.loads(arguments)
                except json.JSONDecodeError:
                    malformed_tool_calls.append(
                        "<tool_call>"
                        + json.dumps(
                            {"name": tool_call["function"]["name"], "arguments": arguments},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "</tool_call>"
                    )
                    continue
            valid_tool_calls.append(tool_call)
        if valid_tool_calls:
            item["tool_calls"] = valid_tool_calls
        else:
            item.pop("tool_calls", None)
        if malformed_tool_calls:
            existing_content = item.get("content")
            malformed_content = "\n".join(malformed_tool_calls)
            item["content"] = (
                f"{existing_content}\n{malformed_content}"
                if isinstance(existing_content, str) and existing_content
                else malformed_content
            )
        rendered.append(item)
    return rendered


def _prepare_openai_tool_request(messages: list, tools, tool_choice):
    """Apply OpenAI tool-choice semantics to tools and rendered messages."""
    if isinstance(tool_choice, str) and tool_choice not in ("auto", "none", "required"):
        raise ValueError(f"Invalid tool_choice: {tool_choice}")
    if tool_choice == "none":
        return messages, None
    if not tools:
        if tool_choice == "required" or isinstance(tool_choice, dict):
            raise ValueError("tool_choice requires a non-empty tools list")
        return messages, None

    selected_tools = list(tools)
    required_name = None
    require_call = tool_choice == "required"
    if isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")
        if choice_type == "function":
            required_name = tool_choice.get("function", {}).get("name")
        elif choice_type == "tool":
            required_name = tool_choice.get("name")
        else:
            raise ValueError(f"Invalid tool_choice type: {choice_type}")
        if not required_name:
            raise ValueError("Named tool_choice requires a tool name")
        if required_name:
            selected_tools = [
                tool for tool in selected_tools if tool.get("function", tool).get("name") == required_name
            ]
            if not selected_tools:
                raise ValueError(f"Unknown tool requested by tool_choice: {required_name}")
            require_call = True

    if not require_call:
        return messages, selected_tools

    instruction = (
        f"You must call the {required_name} tool to answer this request."
        if required_name
        else "You must call one or more of the provided tools to answer this request."
    )
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content")
        if isinstance(content, list):
            messages[0]["content"] = [*content, {"type": "text", "text": instruction}]
        else:
            messages[0]["content"] = f"{content}\n\n{instruction}" if content else instruction
    else:
        messages.insert(0, {"role": "system", "content": instruction})
    return messages, selected_tools


def map_openai_to_eole_settings(openai_request: OpenAIChatRequest) -> dict:
    """
    Map OpenAI parameters to Eole settings.
    """
    settings = {}

    if openai_request.temperature is not None:
        settings["temperature"] = openai_request.temperature

    if openai_request.top_p is not None:
        settings["top_p"] = openai_request.top_p

    if openai_request.max_tokens is not None:
        settings["max_length"] = openai_request.max_tokens

    if openai_request.stop is not None:
        if isinstance(openai_request.stop, str):
            settings["stop"] = [openai_request.stop]
        else:
            settings["stop"] = openai_request.stop

    # Note: presence_penalty, frequency_penalty, logit_bias
    # may not have direct equivalents in your engine
    # You can add custom mappings if your engine supports similar features

    return settings


def _finish_reason(stats):
    return "length" if stats and not stats["stopped_on_eos"] else "stop"


def _continuous_settings(model, request, settings):
    if request.model_extra or request.tools or request.tool_choice or request.n != 1:
        raise ValueError("Continuous chat supports one greedy text completion without tools or extra controls")
    if request.presence_penalty or request.frequency_penalty or request.logit_bias:
        raise ValueError("Continuous chat does not support penalties or logit bias")
    if not request.messages or any(
        msg.role == "tool" or msg.tool_calls or not isinstance(msg.content, str) for msg in request.messages
    ):
        raise ValueError("Continuous chat requires text messages")
    if "top_p" not in request.model_fields_set:
        settings.pop("top_p", None)
    maximum, _ = model.get_model_limits()
    if request.max_completion_tokens is not None:
        if request.max_tokens is not None:
            raise ValueError("Specify only one token limit")
        settings["max_length"] = request.max_completion_tokens
    if settings.setdefault("max_length", maximum) > maximum:
        raise ValueError(f"Token limit exceeds server maximum ({maximum})")
    model.engine.continuous.validate(settings)


def _continuous_error(exc):
    if str(exc) in ("Continuous serving request queue is full", "Continuous pending queue is full"):
        return error_response("chat", 429, str(exc))
    if isinstance(exc, ValueError):
        return _openai_error(400, str(exc), code="invalid_request")
    return error_response("chat", 503, "Continuous generation unavailable")


class _AdmittedStream(StreamingResponse):
    """Wait for scheduler admission before committing SSE headers."""

    async def __call__(self, scope, receive, send):
        async with aclosing(self.body_iterator) as events:
            try:
                first = await anext(events)
            except (ValueError, RuntimeError) as exc:
                await _continuous_error(exc)(scope, receive, send)
                return

            async def admitted():
                yield first
                async for event in events:
                    yield event

            self.body_iterator = admitted()
            await super().__call__(scope, receive, send)


def _openai_error(status_code, message, error_type="invalid_request_error", code=None):
    """Build the OpenAI-shaped error body the chat endpoint returns."""
    error = {"message": message, "type": error_type}
    if code is not None:
        error["code"] = code
    return JSONResponse(status_code=status_code, content={"error": error})


def _content_as_str(content):
    """Normalise a message content to plain text: it can be None or multipart."""
    if content is None:
        return ""
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


class _ChatStreamEncoder:
    """Turn parser output into OpenAI stream chunks, numbering the tool calls."""

    def __init__(self, completion_id, created_ts, model_id, tools):
        self.completion_id = completion_id
        self.created_ts = created_ts
        self.model_id = model_id
        self.tools = tools
        self.tool_index = 0
        self.emitted_tool_call = False

    def _data(self, delta):
        chunk = OpenAIStreamChunk(
            id=self.completion_id,
            created=self.created_ts,
            model=self.model_id,
            choices=[OpenAIStreamChoice(index=0, delta=delta)],
        )
        return f"data: {chunk.model_dump_json()}\n\n"

    def feed(self, parts):
        """Yield the SSE payloads of the parts a parser produced."""
        for kind, value in parts:
            if kind == "reasoning":
                yield self._data(OpenAIStreamDelta(reasoning_content=value))
            elif kind == "text":
                yield self._data(OpenAIStreamDelta(content=value))
            else:
                yield from self._tool_call_data(value)

    def _tool_call_data(self, value):
        """Yield the content then the tool-call payloads of a parsed tool block."""
        content, tool_calls, _ = _parse_openai_response_content(value, self.tools)
        if content:
            yield self._data(OpenAIStreamDelta(content=content))
        if not tool_calls:
            return
        yield self._data(
            OpenAIStreamDelta(
                tool_calls=[
                    {"index": self.tool_index + index, **tool_call.model_dump()}
                    for index, tool_call in enumerate(tool_calls)
                ]
            )
        )
        self.tool_index += len(tool_calls)
        self.emitted_tool_call = True


class OpenAIChatRoutes:
    """OpenAI-compatible chat completions, one method per endpoint family."""

    def __init__(self, server):
        self.server = server

    async def openai_chat(self, request: OpenAIChatRequest):
        """
        OpenAI-compatible chat completions endpoint.
        This allows the server to be used as a drop-in replacement
        for OpenAI or other LLM APIs.
        """
        try:
            if request.n is not None and request.n > 1:
                return _openai_error(
                    400,
                    "Multiple completions (n > 1) not yet supported",
                    code="multiple_completions_not_supported",
                )
            messages = _openai_messages_for_template(request.messages)
            settings = map_openai_to_eole_settings(request)
            model_id = request.model
            if model_id not in self.server.models:
                return _openai_error(404, f"Model '{model_id}' not found", code="model_not_found")
            await self.server.maybe_load_model(model_id)
            model_obj = self.server.models[model_id]
            continuous = getattr(getattr(model_obj, "engine", None), "continuous", None)
            if continuous is not None:
                try:
                    _continuous_settings(model_obj, request, settings)
                except ValueError as exc:
                    return _continuous_error(exc)
            tools = request.tools or None
            tool_choice = request.tool_choice or None
            try:
                messages, tools = _prepare_openai_tool_request(messages, tools, tool_choice)
            except ValueError as exc:
                return _openai_error(400, str(exc), code="invalid_tool_choice")
            if request.stream:
                return self._stream_response(model_obj, model_id, request, messages, settings, tools, tool_choice)
            return await self._completion_response(model_obj, model_id, request, messages, settings, tools, tool_choice)
        except HTTPException as exc:
            if exc.status_code in (503, 504):
                return error_response("chat", exc.status_code, exc.detail)
            if exc.status_code != 429:
                raise
            return _openai_error(429, exc.detail, error_type="rate_limit_error", code="queue_full")
        except Exception as e:
            logger.error(f"Error in OpenAI chat endpoint: {e}")
            return _openai_error(500, str(e), error_type="internal_error", code="internal_error")

    @staticmethod
    def _chat_input(model_obj, request, messages, tools, tool_choice):
        """Render the conversation with the controls the request asked the template for."""
        return model_obj.apply_chat_template(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            enable_thinking=_openai_thinking_enabled(request),
            reasoning_effort=_openai_reasoning_effort(request),
        )

    def _stream_response(self, model_obj, model_id, request, messages, settings, tools, tool_choice):
        """Answer the request with an SSE stream of chat chunks."""
        chat_input = self._chat_input(model_obj, request, messages, tools, tool_choice)
        response = _AdmittedStream if getattr(model_obj.engine, "continuous", None) is not None else StreamingResponse
        return response(
            self._stream_events(model_obj, model_id, chat_input, settings, tools),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    async def _stream_events(self, model_obj, model_id, chat_input, settings, tools):
        """Async generator that yields SSE-formatted data lines."""
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        created_ts = int(time.time())
        prompt_opens_thinking = _chat_prompt_opens_thinking(chat_input)
        stats = {} if getattr(model_obj.engine, "continuous", None) is not None else None
        async with inference_stream(model_obj.engine, chat_input, settings, generation_stats=stats) as chunks:
            first = await anext(chunks, None) if stats is not None else None
            # First chunk: role announcement
            first_chunk = OpenAIStreamChunk(
                id=completion_id,
                created=created_ts,
                model=model_id,
                choices=[
                    OpenAIStreamChoice(
                        index=0,
                        delta=OpenAIStreamDelta(role="assistant"),
                    )
                ],
            )
            yield f"data: {first_chunk.model_dump_json()}\n\n"

            parser = _OpenAIStreamParser(parse_tools=bool(tools), thinking=prompt_opens_thinking)
            stream = _ChatStreamEncoder(completion_id, created_ts, model_id, tools)
            raw_chunks: list = []
            if first is not None:
                raw_chunks.append(first)
                for event in stream.feed(parser.feed(first)):
                    yield event
            async for item in chunks:
                raw_chunks.append(item)
                for event in stream.feed(parser.feed(item)):
                    yield event
            for event in stream.feed(parser.feed("", final=True)):
                yield event

            _log_json_payload("MODEL RESPONSE [openai stream]", "".join(raw_chunks))

            # Final chunk with finish_reason
            final_chunk = OpenAIStreamChunk(
                id=completion_id,
                created=created_ts,
                model=model_id,
                choices=[
                    OpenAIStreamChoice(
                        index=0,
                        delta=OpenAIStreamDelta(),
                        finish_reason="tool_calls" if stream.emitted_tool_call else _finish_reason(stats),
                    )
                ],
            )
            final_data = f"data: {final_chunk.model_dump_json()}\n\n"
            yield final_data
            yield "data: [DONE]\n\n"

    async def _completion_response(self, model_obj, model_id, request, messages, settings, tools, tool_choice):
        """Answer the request with a single chat completion."""
        chat_input = self._chat_input(model_obj, request, messages, tools, tool_choice)
        prompt_opens_thinking = _chat_prompt_opens_thinking(chat_input)
        stats = {}
        if getattr(getattr(model_obj, "engine", None), "continuous", None) is not None:
            prompt_tokens = model_obj.count_tokens(chat_input, is_chat_prompt=True)
            try:
                async with inference_stream(model_obj.engine, chat_input, settings, generation_stats=stats) as chunks:
                    completion_text = "".join([chunk async for chunk in chunks])
            except (RuntimeError, ValueError) as exc:
                return _continuous_error(exc)
            completion_tokens = stats["output_tokens"]
        else:
            _, preds = await model_obj.infer_async(inputs=chat_input, settings=settings, is_chat=False)
            prompt_tokens = estimate_tokens(" ".join(_content_as_str(msg.content) for msg in request.messages))
            completion_text = preds[0][0] if preds and preds[0] else ""
            completion_tokens = estimate_tokens(completion_text)
        content, reasoning_content, response_tool_calls, finish_reason = _parse_openai_complete_response(
            completion_text, tools, thinking=prompt_opens_thinking
        )

        _log_json_payload("MODEL RESPONSE [openai]", completion_text)

        return OpenAIChatResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            object="chat.completion",
            created=int(time.time()),
            model=model_id,
            choices=[
                OpenAIChoice(
                    index=0,
                    message=OpenAIMessage(
                        role="assistant",
                        content=content,
                        reasoning_content=reasoning_content,
                        tool_calls=response_tool_calls or None,
                    ),
                    finish_reason=_finish_reason(stats) if stats else finish_reason,
                )
            ],
            usage=OpenAIUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


def register_openai_chat(app, server):
    """Wire the chat completions routes onto *app*."""
    routes = OpenAIChatRoutes(server)
    # Same order as the two stacked decorators this replaces: the alternate
    # path was registered first, the canonical one last.
    app.post("/openai/chat/completions", response_model=OpenAIChatResponse)(routes.openai_chat)  # Alternative path
    app.post("/v1/chat/completions", response_model=OpenAIChatResponse)(routes.openai_chat)
