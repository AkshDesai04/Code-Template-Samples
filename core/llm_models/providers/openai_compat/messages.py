"""
Neutral messages -> Chat Completions messages.
"""

import json
from typing import Any, List

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.providers.openai_compat.dialect import ChatDialect
from core.llm_models.schemas import GenerationRequest, MediaPart, Message, TextPart, ToolCall, ToolResult
from core.llm_models.utils.media_adapt import adapt_parts

DEFAULT_DOCUMENT_NAME: str = "document"
# Chat Completions takes audio as a bare format name, not a MIME type.
AUDIO_FORMATS: dict[str, str] = {
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
    "audio/mpeg": "mp3", "audio/mp3": "mp3",
}


def encode_media(part: MediaPart, dialect: ChatDialect) -> dict:
    """Encodes one media part as a Chat Completions content block."""
    if part.native is not None:
        raise UnsupportedFeatureError(
            f"A provider-native media object cannot be sent to '{dialect.provider}'.", provider=dialect.provider
        )
    if part.type in ("image", "video", "audio") and part.data is None and part.url is None:
        raise UnsupportedFeatureError(
            f"'{dialect.provider}' needs {part.type} input as inline data or a URL, not a file id.",
            provider=dialect.provider,
        )
    if part.type == "image":
        return {"type": "image_url", "image_url": {"url": part.data_url()}}
    if part.type == "video":
        return {"type": "video_url", "video_url": {"url": part.data_url()}}
    if part.type == "audio":
        audio_format = AUDIO_FORMATS.get((part.mime_type or "").lower())
        if part.data is None or audio_format is None:
            return {"type": "audio_url", "audio_url": {"url": part.data_url()}}
        return {"type": "input_audio", "input_audio": {"data": part.data, "format": audio_format}}

    # Documents: a provider-side file id, or the bytes inline.
    if part.file_id is not None:
        return {"type": "file", "file": {"file_id": part.file_id}}
    if part.data is not None:
        return {"type": "file", "file": {"filename": part.name or DEFAULT_DOCUMENT_NAME, "file_data": part.data_url()}}
    raise UnsupportedFeatureError(
        f"'{dialect.provider}' cannot read a document from a URL; send its bytes or a file id.",
        provider=dialect.provider,
    )


def encode_user_content(message: Message, dialect: ChatDialect) -> Any:
    """Returns a plain string when the turn is text-only, else a block list."""
    parts = adapt_parts(message.parts, dialect.supported_media, dialect.provider)
    if all(isinstance(part, TextPart) for part in parts):
        return "\n\n".join(part.text for part in parts)

    blocks: List[dict] = []
    for part in parts:
        if isinstance(part, TextPart):
            blocks.append({"type": "text", "text": part.text})
        elif isinstance(part, MediaPart):
            blocks.append(encode_media(part, dialect))
    return blocks


def encode_tool_call(call: ToolCall) -> dict:
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
    }


def encode_tool_result(result: ToolResult) -> dict:
    content = result.content
    if not isinstance(content, str):
        content = "\n".join(part.text for part in content if isinstance(part, TextPart))
    if result.is_error:
        content = f"Error: {content}"
    return {"role": "tool", "tool_call_id": result.tool_call_id, "content": content}


def encode_message(message: Message, dialect: ChatDialect) -> List[dict]:
    """One neutral message may become several wire messages (one per tool result)."""
    if message.role == "tool" or message.tool_results:
        return [encode_tool_result(result) for result in message.tool_results]

    if message.role == "assistant":
        encoded: dict = {"role": "assistant", "content": message.text or None}
        if message.tool_calls:
            encoded["tool_calls"] = [encode_tool_call(call) for call in message.tool_calls]
        return [encoded]

    return [{"role": "user", "content": encode_user_content(message, dialect)}]


def build_messages(request: GenerationRequest, dialect: ChatDialect) -> List[dict]:
    messages: List[dict] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})
    for message in request.messages:
        messages.extend(encode_message(message, dialect))
    return messages
