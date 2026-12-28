"""Shared message validation for chat rendering and supervised tokenization."""


def validate_sft_messages(messages, *, infer):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty messages list")
    expected = "user"
    for index, message in enumerate(messages):
        role, text = message["role"], message["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each message needs nonempty text")
        if role == "system" and index == 0:
            pass
        elif role == expected:
            expected = "assistant" if role == "user" else "user"
        else:
            raise ValueError("Expected optional system followed by alternating user and assistant messages")
    if infer and expected != "assistant":
        raise ValueError("Inference requires a final user message")
