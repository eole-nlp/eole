"""Render chat prompts for local inference and serving."""

import datetime
import json
import os

from jinja2.exceptions import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment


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
    - ``{% generation %}`` blocks are stripped before rendering; they mark
      where generation starts in HF's ``apply_chat_template`` but are not
      standard Jinja2 and are not needed for inference.
    - ``tojson`` filter is provided for templates that serialise objects.
    """

    def raise_exception(message):
        raise TemplateError(message)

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
    # Modern HuggingFace models store chat_template as a list of named
    # templates, e.g. [{"name": "default", "template": "..."}, ...].
    # Extract the "default" entry, or fall back to the first entry.
    if isinstance(chat_template, list):
        # Use .get() to safely handle list items that may lack a "template" key.
        template_str = next(
            (t.get("template") for t in chat_template if isinstance(t, dict) and t.get("name") == "default"),
            None,
        )
        if template_str is None and chat_template:
            first = chat_template[0]
            template_str = (
                first.get("template") if isinstance(first, dict) else (first if isinstance(first, str) else None)
            )
        if not isinstance(template_str, str):
            raise TemplateError(f"Model '{model_id}': chat_template list contains no usable template string.")
        chat_template = template_str

    # Guard against any remaining non-string value (e.g. dict or bytes from
    # unexpected config formats) to give a clear error instead of a cryptic
    # "Can't compile non template nodes" TypeError from Jinja2.
    if not isinstance(chat_template, str):
        raise TemplateError(
            f"Model '{model_id}': chat_template has unexpected type "
            f"'{type(chat_template).__name__}' — expected a string. "
            "Check the model's config.json or chat_template.jinja file."
        )

    inputs = _normalize_developer_role(inputs, chat_template)

    # Strip HuggingFace {% generation %} markers — they are used by the
    # HF tokenizer library to mark the generation boundary but are not
    # valid Jinja2 tags and are not needed for inference rendering.
    chat_template = chat_template.replace("{% generation %}", "")

    jinja_env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    jinja_env.globals["raise_exception"] = raise_exception
    # HF templates often call strftime_now() to embed the current date.
    jinja_env.globals["strftime_now"] = datetime.datetime.now().strftime
    # tojson is a common filter used in HF templates to serialise objects.
    jinja_env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)

    template = jinja_env.from_string(chat_template)
    render_kwargs: dict = {
        "messages": inputs,
        "bos_token": "",  # handled in numericalize
        "eos_token": "",  # handled by stop conditions; use literal tokens in template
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
