"""
Normalises an Anthropic ``Message`` into an LLMResponse.

The answer is spread over typed content blocks: ``text`` (possibly with
citations), ``thinking``, ``tool_use``, and server-tool blocks such as
``server_tool_use`` and ``*_tool_result``. All of them are also kept verbatim,
as plain dicts, in ``message.provider_content`` so a later turn can replay them
unchanged.
"""

from typing import Any, Iterable, Optional

from core.llm_models.providers.anthropic.media_handler import PROVIDER_NAME
from core.llm_models.schemas.content import Message, TextPart, ToolCall
from core.llm_models.schemas.results import Citation, FinishReason, LLMResponse, Usage

FINISH_REASONS: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "pause_turn": "pause",
    "refusal": "refusal",
}
# Text interrupted by tool blocks resumes as a new paragraph; adjacent text
# blocks (a sentence split around a citation) join seamlessly.
TEXT_BREAK: str = "\n\n"
TOOL_RESULT_SUFFIX: str = "_tool_result"
CLIENT_TOOL_RESULT: str = "tool_result"


def field(item: Any, name: str, default: Any = None) -> Any:
    """Reads a field from an SDK object or a plain dict alike."""
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def block_to_dict(block: Any) -> dict:
    """A JSON-serialisable copy of a content block, as the API sent it."""
    if isinstance(block, dict):
        return dict(block)
    return block.to_dict()


def finish_reason(stop_reason: Optional[str]) -> FinishReason:
    return FINISH_REASONS.get(stop_reason or "end_turn", "other")


def usage_from(usage: Any) -> Usage:
    """Anthropic already reports uncached input apart from cache reads and writes."""
    if usage is None:
        return Usage()
    return Usage(
        input_tokens=field(usage, "input_tokens") or 0,
        output_tokens=field(usage, "output_tokens") or 0,
        cached_tokens=field(usage, "cache_read_input_tokens") or 0,
        cache_write_tokens=field(usage, "cache_creation_input_tokens") or 0,
    )


def _text_citation(citation: Any) -> Citation:
    # Document citations locate text by character; search results name a
    # source; web search results carry a URL.
    return Citation(
        url=field(citation, "url") or field(citation, "source"),
        title=field(citation, "title") or field(citation, "document_title"),
        cited_text=field(citation, "cited_text"),
        start_index=field(citation, "start_char_index"),
        end_index=field(citation, "end_char_index"),
    )


def _result_citations(block: Any) -> list[Citation]:
    """Sources a server tool (web search, web fetch, ...) retrieved."""
    content = field(block, "content")
    items = content if isinstance(content, list) else [content]
    return [
        Citation(url=field(item, "url"), title=field(item, "title"))
        for item in items
        if item is not None and field(item, "url")
    ]


def block_citations(block: Any) -> list[Citation]:
    block_type = field(block, "type", "")
    if block_type == "text":
        return [_text_citation(citation) for citation in field(block, "citations") or []]
    if block_type.endswith(TOOL_RESULT_SUFFIX) and block_type != CLIENT_TOOL_RESULT:
        return _result_citations(block)
    return []


def tool_call_from(block: Any) -> ToolCall:
    return ToolCall(id=field(block, "id"), name=field(block, "name"), arguments=field(block, "input") or {})


def tool_calls_in(blocks: Iterable[Any]) -> list[ToolCall]:
    """Client tool calls only: server tools run on Anthropic's side."""
    return [tool_call_from(block) for block in blocks if field(block, "type") == "tool_use"]


def citations_in(blocks: Iterable[Any]) -> list[Citation]:
    return [citation for block in blocks for citation in block_citations(block)]


def join_text(blocks: Iterable[Any]) -> str:
    pieces: list[str] = []
    previous_was_text = True
    for block in blocks:
        is_text = field(block, "type") == "text"
        if is_text:
            if pieces and not previous_was_text:
                pieces.append(TEXT_BREAK)
            pieces.append(field(block, "text") or "")
        previous_was_text = is_text
    return "".join(pieces)


def parse_message(message: Any) -> LLMResponse:
    blocks = list(field(message, "content") or [])
    text = join_text(blocks)
    reasoning = "\n".join(
        field(block, "thinking") for block in blocks if field(block, "type") == "thinking" and field(block, "thinking")
    )
    tool_calls = tool_calls_in(blocks)
    content: list[Any] = [TextPart(text=text)] if text else []

    return LLMResponse(
        text=text,
        reasoning=reasoning.strip() or None,
        tool_calls=tool_calls,
        citations=citations_in(blocks),
        usage=usage_from(field(message, "usage")),
        finish_reason=finish_reason(field(message, "stop_reason")),
        model=field(message, "model") or "",
        provider=PROVIDER_NAME,
        response_id=field(message, "id"),
        message=Message(
            role="assistant",
            content=content + tool_calls,
            provider=PROVIDER_NAME,
            provider_content=[block_to_dict(block) for block in blocks],
        ),
        raw=message,
    )
