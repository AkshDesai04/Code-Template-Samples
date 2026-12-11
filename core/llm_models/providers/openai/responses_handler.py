"""
Responses API ``Response`` objects -> neutral results.
"""

from typing import Any, List, Optional

from core.llm_models.providers.openai.client import PROVIDER_NAME
from core.llm_models.providers.openai.errors import failure_of
from core.llm_models.providers.openai_compat.response_handler import parse_arguments
from core.llm_models.reasoning import join_reasoning
from core.llm_models.schemas import (
    Citation, FinishReason, GenerationRequest, LLMResponse, MediaPart, Message, TextPart, ToolCall, Usage,
)

INCOMPLETE_REASONS: dict[str, FinishReason] = {"max_output_tokens": "length", "content_filter": "content_filter"}
# A background response is still running: the caller polls or resumes it.
PENDING_STATUSES: frozenset = frozenset({"queued", "in_progress"})
IMAGE_GENERATION_TOOL: str = "image_generation"
DEFAULT_IMAGE_FORMAT: str = "png"


def parse_usage(usage: Any) -> Usage:
    """input_tokens includes cache reads and writes; split them out."""
    if usage is None:
        return Usage()
    details = getattr(usage, "input_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    written = getattr(details, "cache_write_tokens", 0) or 0
    return Usage(
        input_tokens=max((getattr(usage, "input_tokens", 0) or 0) - cached - written, 0),
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        cached_tokens=cached,
        cache_write_tokens=written,
        reasoning_tokens=getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", 0) or 0,
    )


def parse_citation(annotation: Any) -> Optional[Citation]:
    kind = getattr(annotation, "type", None)
    if kind == "url_citation":
        return Citation(url=annotation.url, title=annotation.title,
                        start_index=annotation.start_index, end_index=annotation.end_index)
    if kind == "file_citation":
        return Citation(title=annotation.filename, start_index=annotation.index)
    if kind == "container_file_citation":
        return Citation(title=annotation.filename, start_index=annotation.start_index, end_index=annotation.end_index)
    return None


def to_tool_call(item: Any) -> ToolCall:
    return ToolCall(id=item.call_id, name=item.name, arguments=parse_arguments(item.arguments))


def generated_image_mime(request: GenerationRequest) -> str:
    """Generated images come back as bare base64; their format is whatever the tool asked for."""
    for tool in request.native_tools:
        if isinstance(tool, dict) and tool.get("type") == IMAGE_GENERATION_TOOL:
            return f"image/{tool.get('output_format') or DEFAULT_IMAGE_FORMAT}"
    return f"image/{DEFAULT_IMAGE_FORMAT}"


def finish_reason_for(response: Any, refused: bool, has_tool_calls: bool) -> FinishReason:
    if refused:
        return "refusal"
    status = getattr(response, "status", None)
    if status == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        return INCOMPLETE_REASONS.get(reason or "", "other")
    if has_tool_calls:
        return "tool_calls"
    if status in PENDING_STATUSES:
        return "pause"
    return "stop" if status in (None, "completed") else "other"


def output_items(response: Any) -> List[dict]:
    """The output as JSON-ready input items, for replay in a later turn."""
    return [item.model_dump(mode="json", exclude_none=True) for item in getattr(response, "output", None) or []]


def parse_response(response: Any, request: GenerationRequest) -> LLMResponse:
    failure = failure_of(response)
    if failure is not None:
        raise failure

    texts: List[str] = []
    reasoning: List[str] = []
    tool_calls: List[ToolCall] = []
    citations: List[Citation] = []
    media: List[MediaPart] = []
    logprobs: List[Any] = []
    refused = False

    for item in getattr(response, "output", None) or []:
        kind = getattr(item, "type", None)
        if kind == "message":
            for part in item.content:
                if part.type == "refusal":
                    refused = True
                    continue
                texts.append(part.text)
                citations.extend(filter(None, map(parse_citation, part.annotations or [])))
                logprobs.extend(log.model_dump() for log in part.logprobs or [])
        elif kind == "reasoning":
            # Summaries are what OpenAI models return; raw reasoning text comes from open-weight ones.
            reasoning.extend(summary.text for summary in item.summary)
            reasoning.extend(content.text for content in item.content or [])
        elif kind == "function_call":
            tool_calls.append(to_tool_call(item))
        elif kind == "image_generation_call" and item.result:
            media.append(MediaPart(type="image", mime_type=generated_image_mime(request), data=item.result))

    text = "".join(texts)
    content: List[Any] = ([TextPart(text=text)] if text else []) + tool_calls
    return LLMResponse(
        text=text,
        reasoning=join_reasoning(reasoning),
        tool_calls=tool_calls,
        citations=citations,
        media=media,
        logprobs=logprobs or None,
        usage=parse_usage(getattr(response, "usage", None)),
        finish_reason=finish_reason_for(response, refused, bool(tool_calls)),
        model=getattr(response, "model", None) or request.model,
        provider=PROVIDER_NAME,
        response_id=getattr(response, "id", None),
        message=Message(role="assistant", content=content, provider=PROVIDER_NAME, provider_content=output_items(response)),
        raw=response,
    )
