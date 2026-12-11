"""
Neutral messages -> Responses API input items.

An assistant turn this provider produced earlier carries its original output
items in ``provider_content``; those are replayed verbatim, because reasoning
models need their reasoning items back alongside the function calls they led
to. Any other turn is rebuilt from its neutral content.
"""

import json
from typing import Any, List, Union

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.providers.openai.client import PROVIDER_NAME
from core.llm_models.schemas import MediaPart, Message, TextPart, ToolCall, ToolResult
from core.llm_models.utils.media_adapt import adapt_parts

# The Responses API takes images and files; audio has no input type there,
# and video is sampled into frames locally.
SUPPORTED_MEDIA: frozenset = frozenset({"image", "document"})
IMAGE_DETAIL: str = "auto"
DEFAULT_DOCUMENT_NAME: str = "document"
ERROR_PREFIX: str = "Error: "


def encode_media(part: MediaPart) -> dict:
    if part.native is not None:
        raise UnsupportedFeatureError("A provider-native media object cannot be sent to OpenAI.", provider=PROVIDER_NAME)
    if part.type == "image":
        if part.file_id is not None:
            return {"type": "input_image", "file_id": part.file_id, "detail": IMAGE_DETAIL}
        return {"type": "input_image", "image_url": part.data_url(), "detail": IMAGE_DETAIL}
    if part.file_id is not None:
        return {"type": "input_file", "file_id": part.file_id}
    if part.url is not None:
        return {"type": "input_file", "file_url": part.url}
    return {"type": "input_file", "filename": part.name or DEFAULT_DOCUMENT_NAME, "file_data": part.data_url()}


def encode_content(parts: List[Any]) -> List[dict]:
    blocks: List[dict] = []
    for part in adapt_parts(parts, SUPPORTED_MEDIA, PROVIDER_NAME):
        if isinstance(part, TextPart):
            blocks.append({"type": "input_text", "text": part.text})
        elif isinstance(part, MediaPart):
            blocks.append(encode_media(part))
    return blocks


def encode_tool_call(call: ToolCall) -> dict:
    return {"type": "function_call", "call_id": call.id, "name": call.name, "arguments": json.dumps(call.arguments)}


def encode_tool_output(result: ToolResult) -> Union[str, List[dict]]:
    """Tool output may itself hold images or files, which the API accepts as a list."""
    if isinstance(result.content, str):
        return ERROR_PREFIX + result.content if result.is_error else result.content
    blocks = encode_content(list(result.content))
    if result.is_error:
        blocks.insert(0, {"type": "input_text", "text": ERROR_PREFIX.strip()})
    return blocks


def encode_tool_result(result: ToolResult) -> dict:
    return {"type": "function_call_output", "call_id": result.tool_call_id, "output": encode_tool_output(result)}


def encode_assistant(message: Message) -> List[dict]:
    replay = message.replay_for(PROVIDER_NAME)
    if replay:
        return list(replay)
    items: List[dict] = [{"role": "assistant", "content": message.text}] if message.text else []
    return items + [encode_tool_call(call) for call in message.tool_calls]


def encode_message(message: Message) -> List[dict]:
    """One neutral message may become several items (one per tool call or result)."""
    if message.role == "tool" or message.tool_results:
        return [encode_tool_result(result) for result in message.tool_results]
    if message.role == "assistant":
        return encode_assistant(message)
    return [{"role": "user", "content": encode_content(message.parts)}]


def build_input(messages: List[Message]) -> List[dict]:
    items: List[dict] = []
    for message in messages:
        items.extend(encode_message(message))
    return items
