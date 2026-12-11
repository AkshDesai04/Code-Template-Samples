"""
Chat Completions responses and stream chunks -> neutral results.
"""

import json
from typing import Any, Iterable, Iterator, List, Optional

from core.llm_models.providers.openai_compat.dialect import ChatDialect
from core.llm_models.schemas import Citation, FinishReason, GenerationRequest, LLMResponse, MediaPart, StreamEvent, ToolCall, Usage
from core.llm_models.streaming import StreamAccumulator

FINISH_REASONS: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "content_filter": "content_filter",
}
# Servers disagree on what the reasoning field is called.
REASONING_FIELDS: tuple[str, ...] = ("reasoning_content", "reasoning")
GENERATED_AUDIO_MIME: str = "audio/wav"


def read_reasoning(source: Any) -> Optional[str]:
    for field_name in REASONING_FIELDS:
        value = getattr(source, field_name, None)
        if isinstance(value, str) and value:
            return value
    return None


def parse_usage(usage: Any) -> Usage:
    """prompt_tokens includes cached tokens on this protocol; split them out."""
    if usage is None:
        return Usage()
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
    return Usage(
        input_tokens=max(prompt_tokens - cached, 0),
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        cached_tokens=cached,
        reasoning_tokens=reasoning,
    )


def parse_arguments(raw: Optional[str]) -> dict:
    """Tool arguments arrive as a JSON string that models occasionally mangle."""
    try:
        parsed = json.loads(raw) if raw else {}
    except ValueError:
        return {"_raw": raw}
    return parsed if isinstance(parsed, dict) else {"_value": parsed}


def parse_citations(payload: Any, message: Any = None) -> List[Citation]:
    """Collects OpenAI url_citation annotations and Perplexity-style source lists."""
    citations = [
        Citation(url=annotation.url_citation.url, title=getattr(annotation.url_citation, "title", None))
        for annotation in getattr(message, "annotations", None) or []
        if getattr(annotation, "url_citation", None) is not None
    ]
    for result in getattr(payload, "search_results", None) or []:
        result = result if isinstance(result, dict) else getattr(result, "__dict__", {})
        citations.append(Citation(url=result.get("url"), title=result.get("title")))
    if not citations:
        citations = [Citation(url=url) for url in getattr(payload, "citations", None) or [] if isinstance(url, str)]
    return citations


def parse_completion(completion: Any, request: GenerationRequest, dialect: ChatDialect) -> LLMResponse:
    choice = completion.choices[0]
    message = choice.message
    tool_calls = [
        ToolCall(id=call.id, name=call.function.name, arguments=parse_arguments(call.function.arguments))
        for call in getattr(message, "tool_calls", None) or []
        if getattr(call, "function", None) is not None
    ]

    text = message.content or ""
    media: List[MediaPart] = []
    audio = getattr(message, "audio", None)
    if audio is not None and getattr(audio, "data", None):
        media.append(MediaPart(type="audio", mime_type=GENERATED_AUDIO_MIME, data=audio.data))
        text = text or getattr(audio, "transcript", "") or ""

    refused = bool(getattr(message, "refusal", None))
    finish_reason: FinishReason = "refusal" if refused else FINISH_REASONS.get(choice.finish_reason or "", "other")
    logprobs = getattr(choice, "logprobs", None)

    return LLMResponse(
        text=text,
        parsed=getattr(message, "parsed", None),
        reasoning=read_reasoning(message),
        tool_calls=tool_calls,
        citations=parse_citations(completion, message),
        media=media,
        logprobs=logprobs.model_dump() if hasattr(logprobs, "model_dump") else logprobs,
        usage=parse_usage(getattr(completion, "usage", None)),
        finish_reason="tool_calls" if tool_calls and not refused else finish_reason,
        model=getattr(completion, "model", None) or request.model,
        provider=dialect.provider,
        response_id=getattr(completion, "id", None),
        raw=completion,
    )


def stream_completion(chunks: Iterable[Any], request: GenerationRequest, dialect: ChatDialect) -> Iterator[StreamEvent]:
    accumulator = StreamAccumulator(
        provider=dialect.provider, model=request.model, split_think_tags=dialect.split_think_tags
    )
    # Tool calls arrive as fragments keyed by index: id and name once, then
    # the argument JSON a few characters at a time.
    pending: dict[int, dict] = {}
    last_chunk: Any = None

    for chunk in chunks:
        last_chunk = chunk
        accumulator.response_id = accumulator.response_id or getattr(chunk, "id", None)
        if getattr(chunk, "usage", None) is not None:
            yield accumulator.record_usage(parse_usage(chunk.usage), raw=chunk)

        for choice in getattr(chunk, "choices", None) or []:
            delta = getattr(choice, "delta", None)
            if delta is not None:
                yield from accumulator.reasoning(read_reasoning(delta), raw=chunk)
                yield from accumulator.text(getattr(delta, "content", None), raw=chunk)
                for fragment in getattr(delta, "tool_calls", None) or []:
                    entry = pending.setdefault(fragment.index, {"id": None, "name": "", "arguments": ""})
                    entry["id"] = fragment.id or entry["id"]
                    function = getattr(fragment, "function", None)
                    entry["name"] += getattr(function, "name", None) or ""
                    entry["arguments"] += getattr(function, "arguments", None) or ""
            if choice.finish_reason:
                accumulator.finish_reason = FINISH_REASONS.get(choice.finish_reason, "other")

    for index in sorted(pending):
        entry = pending[index]
        call = ToolCall(id=entry["id"] or f"call_{index}", name=entry["name"], arguments=parse_arguments(entry["arguments"]))
        yield accumulator.tool_call(call, raw=last_chunk)
    for citation in parse_citations(last_chunk):
        yield accumulator.citation(citation, raw=last_chunk)
    yield from accumulator.finish(raw=last_chunk)
