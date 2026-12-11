"""
Converts neutral Messages into Ollama chat messages.
"""

from typing import Any

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.providers.ollama.config import PROVIDER_NAME
from core.llm_models.providers.ollama.media_handler import split_parts
from core.llm_models.schemas.content import MediaPart, Message, TextPart, ToolCall, ToolResult
from core.llm_models.schemas.request import GenerationRequest

THINKING_KEY: str = "thinking"
TOOL_MEDIA_MESSAGE: str = "The 'ollama' provider cannot return media inside a tool result; send text."


def tool_call_message(call: ToolCall) -> dict[str, Any]:
    return {"function": {"name": call.name, "arguments": call.arguments}}


def tool_result_message(result: ToolResult, names: dict[str, str]) -> dict[str, Any]:
    """Ollama has no call ids, so the result is tied back to its call by tool name."""
    if isinstance(result.content, str):
        content = result.content
    elif any(isinstance(part, MediaPart) for part in result.content):
        raise UnsupportedFeatureError(TOOL_MEDIA_MESSAGE, provider=PROVIDER_NAME)
    else:
        content = "".join(part.text for part in result.content if isinstance(part, TextPart))

    message: dict[str, Any] = {"role": "tool", "content": content}
    tool_name = result.name or names.get(result.tool_call_id)
    if tool_name:
        message["tool_name"] = tool_name
    return message


def convert_message(message: Message, names: dict[str, str]) -> list[dict[str, Any]]:
    """One neutral message may expand to several: each tool result is its own turn."""
    parts = message.parts
    names.update({call.id: call.name for call in message.tool_calls})
    results = [tool_result_message(result, names) for result in message.tool_results]
    if message.role == "tool":
        return results

    text, images = split_parts(part for part in parts if isinstance(part, (TextPart, MediaPart)))
    converted: dict[str, Any] = {"role": message.role, "content": text}
    if images:
        converted["images"] = images
    if message.tool_calls:
        converted["tool_calls"] = [tool_call_message(call) for call in message.tool_calls]
    # Replaying the model's own thinking keeps multi-step tool use coherent.
    replay = message.replay_for(PROVIDER_NAME)
    if isinstance(replay, dict) and replay.get(THINKING_KEY):
        converted[THINKING_KEY] = replay[THINKING_KEY]
    return [converted, *results]


def build_messages(request: GenerationRequest) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})
    names: dict[str, str] = {}
    for message in request.messages:
        messages.extend(convert_message(message, names))
    return messages
