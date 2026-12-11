"""
Neutral conversation -> Gemini ``contents``.

Gemini has two roles, ``user`` and ``model``; tool results travel as
``function_response`` parts in a user turn. An assistant turn Gemini produced
itself is replayed verbatim from ``provider_content``, because thinking models
reject multi-step function calling unless the original thought signatures come
back unchanged.
"""

from typing import Any, Optional

from google.genai import types

from core.llm_models.errors import InvalidRequestError
from core.llm_models.providers.gemini import media_handler
from core.llm_models.schemas import MediaPart, Message, TextPart, ToolCall, ToolResult

PROVIDER_NAME: str = "google"
ROLE_MAP: dict[str, str] = {"user": "user", "tool": "user", "assistant": "model"}
# Ids minted locally when Gemini returns a call without one. They are never sent
# back: Gemini then pairs results with calls by name and order, as it intends.
GENERATED_ID_PREFIX: str = "gemini-call-"
OUTPUT_KEY: str = "output"
ERROR_KEY: str = "error"


def is_generated_id(call_id: Optional[str]) -> bool:
    return not call_id or call_id.startswith(GENERATED_ID_PREFIX)


def native_content_dump(content: types.Content) -> dict:
    """The JSON-serialisable form kept in ``Message.provider_content``."""
    return content.model_dump(mode="json", exclude_none=True)


def _replay(payload: Any) -> types.Content:
    return payload if isinstance(payload, types.Content) else types.Content.model_validate(payload)


def _result_text(result: ToolResult) -> str:
    if isinstance(result.content, str):
        return result.content
    return "".join(part.text for part in result.content if isinstance(part, TextPart))


def _function_response(result: ToolResult, call_names: dict[str, str]) -> types.Part:
    name = result.name or call_names.get(result.tool_call_id)
    if not name:
        raise InvalidRequestError(
            f"Tool result '{result.tool_call_id}' has no name and matches no earlier call.", provider=PROVIDER_NAME
        )
    media = [part for part in result.content if isinstance(part, MediaPart)] if isinstance(result.content, list) else []
    response = types.FunctionResponse(
        name=name,
        id=None if is_generated_id(result.tool_call_id) else result.tool_call_id,
        response={ERROR_KEY if result.is_error else OUTPUT_KEY: _result_text(result)},
    )
    if media:
        # Set only when needed: multimodal function responses are a newer SDK field.
        response.parts = [media_handler.to_tool_result_part(item) for item in media]
    return types.Part(function_response=response)


def _function_call(call: ToolCall) -> types.Part:
    return types.Part(function_call=types.FunctionCall(
        name=call.name, args=call.arguments, id=None if is_generated_id(call.id) else call.id,
    ))


def _to_part(part: Any, client: Any, call_names: dict[str, str]) -> types.Part:
    if isinstance(part, TextPart):
        return types.Part(text=part.text)
    if isinstance(part, MediaPart):
        return media_handler.to_part(part, client)
    if isinstance(part, ToolCall):
        return _function_call(part)
    return _function_response(part, call_names)


def build_contents(messages: list[Message], client: Any) -> list[types.Content]:
    """Translates the conversation, replaying Gemini's own turns verbatim."""
    contents: list[types.Content] = []
    call_names: dict[str, str] = {}

    for message in messages:
        call_names.update({call.id: call.name for call in message.tool_calls})
        native = message.replay_for(PROVIDER_NAME)
        if native is not None:
            contents.append(_replay(native))
            continue
        parts = [_to_part(part, client, call_names) for part in message.parts]
        if parts:
            contents.append(types.Content(role=ROLE_MAP[message.role], parts=parts))
    return contents
