"""
Turns Ollama chat responses (whole or streamed) into neutral results.
"""

import hashlib
import json
from typing import Any, Iterable, Iterator, Optional

from core.llm_models.providers.ollama.config import PROVIDER_NAME
from core.llm_models.providers.ollama.message_builder import THINKING_KEY
from core.llm_models.reasoning import join_reasoning, split_think_tags
from core.llm_models.schemas.content import Message, TextPart, ToolCall
from core.llm_models.schemas.results import FinishReason, LLMResponse, StreamEvent, Usage
from core.llm_models.streaming import StreamAccumulator

FINISH_REASONS: dict[str, FinishReason] = {"stop": "stop", "length": "length"}
CALL_ID_PREFIX: str = "call_"
CALL_ID_HEX_LENGTH: int = 12


def call_id(name: str, arguments: dict, index: int) -> str:
    """Ollama issues no tool call ids; a content hash keeps ours stable across replays."""
    payload = json.dumps([name, arguments, index], sort_keys=True, default=str)
    return CALL_ID_PREFIX + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:CALL_ID_HEX_LENGTH]


def parse_tool_calls(message: Any, offset: int = 0) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for index, call in enumerate(message.tool_calls or [], start=offset):
        arguments = dict(call.function.arguments or {})
        calls.append(ToolCall(id=call_id(call.function.name, arguments, index), name=call.function.name, arguments=arguments))
    return calls


def finish_reason_for(done_reason: Optional[str], has_tool_calls: bool) -> FinishReason:
    if has_tool_calls:
        return "tool_calls"
    return FINISH_REASONS.get(done_reason or "stop", "other")


def parse_usage(chunk: Any) -> Usage:
    return Usage(input_tokens=chunk.prompt_eval_count or 0, output_tokens=chunk.eval_count or 0)


def parse_logprobs(chunk: Any) -> Optional[list[dict]]:
    return [entry.model_dump() for entry in chunk.logprobs] if chunk.logprobs else None


def parse_response(response: Any, model: str) -> LLMResponse:
    message = response.message
    text, inline = split_think_tags(message.content or "")
    thinking = message.thinking or None
    tool_calls = parse_tool_calls(message)
    content: list[Any] = ([TextPart(text=text)] if text else []) + tool_calls
    return LLMResponse(
        text=text or "",
        reasoning=join_reasoning([thinking, inline]),
        tool_calls=tool_calls,
        logprobs=parse_logprobs(response),
        usage=parse_usage(response),
        finish_reason=finish_reason_for(response.done_reason, bool(tool_calls)),
        model=model,
        provider=PROVIDER_NAME,
        message=Message(
            role="assistant", content=content, provider=PROVIDER_NAME,
            provider_content={THINKING_KEY: thinking} if thinking else None,
        ),
        raw=response,
    )


def stream_events(chunks: Iterable[Any], model: str) -> Iterator[StreamEvent]:
    """Inline ``<think>`` tags are split by the accumulator; the native ``thinking`` field goes straight to reasoning."""
    accumulator = StreamAccumulator(provider=PROVIDER_NAME, model=model, split_think_tags=True)
    thinking: list[str] = []
    logprobs: list[dict] = []
    tool_call_count = 0
    done_reason: Optional[str] = None
    last: Any = None

    for chunk in chunks:
        last = chunk
        message = chunk.message
        if message.thinking:
            thinking.append(message.thinking)
            yield from accumulator.reasoning(message.thinking, chunk)
        yield from accumulator.text(message.content, chunk)
        for call in parse_tool_calls(message, offset=tool_call_count):
            tool_call_count += 1
            yield accumulator.tool_call(call, chunk)
        logprobs.extend(parse_logprobs(chunk) or [])
        if chunk.done:
            done_reason = chunk.done_reason
            yield accumulator.record_usage(parse_usage(chunk), chunk)

    accumulator.logprobs = logprobs or None
    accumulator.finish_reason = finish_reason_for(done_reason, tool_call_count > 0)
    if thinking:
        accumulator.provider_content = {THINKING_KEY: "".join(thinking)}
    yield from accumulator.finish(last)
