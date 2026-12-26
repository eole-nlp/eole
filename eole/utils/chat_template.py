"""Render chat prompts for local inference and serving."""

import datetime
import json
import os

from jinja2.ext import Extension
from jinja2.exceptions import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment


class GenerationBlock(Extension):
    """Render the contents of HF assistant spans, respecting Jinja whitespace control."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def normalize_chat_template(value):
    """Convert tokenizer_config.json named entries into a template mapping."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, list):
        if len(value) == 1 and isinstance(value[0], str):
            return value[0]
        named = {}
        for entry in value:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise ValueError("Expected named chat_template entries")
            name = entry["name"]
            if name in named:
                raise ValueError(f"Duplicate chat_template name: {name}")
            named[name] = entry.get("template")
        value = named
    if (
        not isinstance(value, dict)
        or not value
        or not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in value.items())
    ):
        raise ValueError("Expected a chat_template string or nonempty named templates")
    return value


def _normalize_developer_role(messages: list, chat_template: str) -> list:
    """Map developer instructions for templates without GPT-OSS role semantics."""
    if "<|channel|>" in chat_template:
        return messages
    normalized = []
    for message in messages:
        if message.get("role") == "developer":
            message = {**message, "role": "system"}
        normalized.append(message)
    return normalized


def render_chat_template(
    inputs,
    *,
    chat_template,
    model_path,
    model_id,
    tools=None,
    tool_choice=None,
    enable_thinking=False,
    reasoning_effort=None,
    config=None,
):
    """
    Render the model input based on the model chat template
    and the request inputs.

    Optional *tools* (list of OpenAI-style function tool dicts) and
    *tool_choice* are forwarded as Jinja2 template variables so that
    models whose templates understand them can emit the appropriate
    prompting tokens.

    HuggingFace template compatibility:
    - ``strftime_now`` global is available for templates that embed the
      current date/time (e.g. Llama 3.3).
    - ``{% generation %}`` blocks render their contents for inference.
    - ``tojson`` filter is provided for templates that serialise objects.
    """

    def raise_exception(message):
        raise TemplateError(message)

    if "sft_tokenize" in (getattr(config, "transforms", None) or []):
        # The transform owns role headers, turn boundaries and tokenization.
        if tools or tool_choice not in (None, "none", "auto"):
            raise TemplateError("sft_tokenize does not support tool calls")
        from eole.transforms.sft import validate_sft_messages

        if not isinstance(inputs, list) or not all(isinstance(m, dict) for m in inputs):
            raise TemplateError("Expected a list of message objects")
        messages = _normalize_developer_role(inputs, "")
        try:
            validate_sft_messages(messages, infer=True)
        except (KeyError, ValueError) as exc:
            raise TemplateError(str(exc)) from exc
        return json.dumps({"messages": messages}, ensure_ascii=False)

    if chat_template is None:
        # Fall back to a standalone chat_template.jinja file in the model
        # directory (used by some modern HF models that don't embed the
        # template in tokenizer_config.json or config.json).
        jinja_file = os.path.join(model_path, "chat_template.jinja")
        if os.path.exists(jinja_file):
            with open(jinja_file, encoding="utf-8") as f:
                chat_template = f.read()
        else:
            raise TemplateError(
                f"Model '{model_id}' has no chat_template configured. "
                "Set chat_template in the model's inference config or provide "
                "a chat_template.jinja file in the model directory."
            )
    try:
        chat_template = normalize_chat_template(chat_template)
    except ValueError as exc:
        raise TemplateError(f"Model '{model_id}': {exc}") from exc
    if isinstance(chat_template, dict):
        if tools is not None and "tool_use" in chat_template:
            chat_template = chat_template["tool_use"]
        else:
            chat_template = chat_template.get("default", next(iter(chat_template.values())))

    inputs = _normalize_developer_role(inputs, chat_template)
    jinja_env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[GenerationBlock])
    jinja_env.globals["raise_exception"] = raise_exception
    # HF templates often call strftime_now() to embed the current date.
    jinja_env.globals["strftime_now"] = datetime.datetime.now().strftime
    # tojson is a common filter used in HF templates to serialise objects.
    jinja_env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)

    template = jinja_env.from_string(chat_template)
    render_kwargs: dict = {
        "messages": inputs,
        "bos_token": getattr(config, "bos_token", None) or "",
        "eos_token": getattr(config, "eos_token", None) or "",
        "add_generation_prompt": True,
        # Many Qwen3 / "thinking" model templates gate on this value.
        "enable_thinking": enable_thinking,
    }
    if reasoning_effort is not None:
        render_kwargs["reasoning_effort"] = reasoning_effort
    if tools is not None:
        render_kwargs["tools"] = tools
    if tool_choice is not None:
        render_kwargs["tool_choice"] = tool_choice
    return template.render(**render_kwargs)
