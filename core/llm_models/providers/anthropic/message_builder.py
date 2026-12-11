"""
Converts the neutral conversation into Anthropic ``messages``.

Anthropic has only ``user`` and ``assistant`` turns: tool results travel in a
user turn as ``tool_result`` blocks, and every result answering one assistant
turn must sit in that single user message. An assistant turn this provider
produced earlier is replayed from its stored native blocks, because thinking
blocks carry signatures the API checks byte for byte.
"""

from typing import Any

from core.llm_models.providers.anthropic.media_handler import PROVIDER_NAME, content_blocks, media_block, text_block
from core.llm_models.schemas.content import MediaPart, Message, TextPart, ToolCall, ToolResult


def _tool_result_content(result: ToolResult) -> Any:
    if isinstance(result.content, str):
        return result.content
    return [
        media_block(part) if isinstance(part, MediaPart) else text_block(part.text)
        for part in result.content
        if isinstance(part, MediaPart) or (isinstance(part, TextPart) and part.text)
    ]


def tool_result_block(result: ToolResult) -> dict:
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": result.tool_call_id,
        "content": _tool_result_content(result),
    }
    if result.is_error:
        block["is_error"] = True
    return block


def tool_use_block(call: ToolCall) -> dict:
    return {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}


def _assistant_content(message: Message) -> list[Any]:
    replay = message.replay_for(PROVIDER_NAME)
    if replay is not None:
        return list(replay)
    blocks: list[Any] = [text_block(message.text)] if message.text else []
    return blocks + [tool_use_block(call) for call in message.tool_calls]


def _user_content(message: Message, cite: bool) -> list[Any]:
    # tool_result blocks must open the user turn that answers a tool call.
    results = [tool_result_block(result) for result in message.tool_results]
    others = [part for part in message.parts if isinstance(part, (TextPart, MediaPart))]
    return results + content_blocks(others, cite=cite)


def _is_tool_results_only(entry: dict) -> bool:
    return entry["role"] == "user" and all(
        isinstance(block, dict) and block.get("type") == "tool_result" for block in entry["content"]
    )


def build_messages(messages: list[Message], *, cite_documents: bool = False) -> list[dict]:
    """Returns the ``messages`` argument, merging split tool-result turns."""
    built: list[dict] = []
    for message in messages:
        if message.role == "assistant":
            entry = {"role": "assistant", "content": _assistant_content(message)}
        else:
            entry = {"role": "user", "content": _user_content(message, cite_documents)}
        if not entry["content"]:
            continue

        # Callers that store one tool result per message still produce one
        # user turn, which is what the API expects after parallel tool calls.
        if built and _is_tool_results_only(entry) and _is_tool_results_only(built[-1]):
            built[-1]["content"].extend(entry["content"])
        else:
            built.append(entry)
    return built

