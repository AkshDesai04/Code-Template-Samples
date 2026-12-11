"""
generate_content_stream chunks -> StreamEvents.

Gemini streams whole Parts: text and thoughts arrive as fragments, function
calls arrive complete. Fragments are folded back together for the replayable
``provider_content``, keeping the thought signature that the closing fragment
of a block carries.
"""

from typing import Iterable, Iterator, Optional

from google.genai import types

from core.llm_models.errors import ContentFilterError
from core.llm_models.providers.gemini.citations import extract_citations, unique
from core.llm_models.providers.gemini.contents import native_content_dump
from core.llm_models.providers.gemini.parts import candidate_parts, classify, to_logprobs, to_usage
from core.llm_models.providers.gemini.response_handler import first_candidate, map_finish_reason, prompt_blocked
from core.llm_models.schemas import FinishReason, MediaPart, StreamEvent
from core.llm_models.streaming import StreamAccumulator

PROVIDER_NAME: str = "google"
MODEL_ROLE: str = "model"
TEXT_FIELDS: frozenset = frozenset({"text", "thought", "thought_signature"})


def _is_text_fragment(part: types.Part) -> bool:
    return part.text is not None and set(part.model_dump(exclude_none=True)) <= TEXT_FIELDS


def merge_part(parts: list[types.Part], part: types.Part) -> None:
    """Appends ``part``, joining it to the previous fragment of the same open text block."""
    previous = parts[-1] if parts else None
    if (
        previous is not None and _is_text_fragment(previous) and _is_text_fragment(part)
        and bool(previous.thought) == bool(part.thought) and previous.thought_signature is None
    ):
        parts[-1] = types.Part(
            text=previous.text + part.text, thought=previous.thought, thought_signature=part.thought_signature,
        )
    else:
        parts.append(part)


def stream_events(chunks: Iterable[types.GenerateContentResponse], model: str) -> Iterator[StreamEvent]:
    accumulator = StreamAccumulator(provider=PROVIDER_NAME, model=model)
    native_parts: list[types.Part] = []
    media: list[MediaPart] = []
    logprobs: list[dict] = []
    seen_citations: set = set()
    finish: Optional[FinishReason] = None
    last_chunk: Optional[types.GenerateContentResponse] = None

    for chunk in chunks:
        last_chunk = chunk
        if prompt_blocked(chunk):
            raise ContentFilterError("Gemini blocked the prompt.", provider=PROVIDER_NAME)
        candidate = first_candidate(chunk)

        for part in candidate_parts(candidate):
            merge_part(native_parts, part)
            kind, value = classify(part)
            if kind == "text":
                yield from accumulator.text(value, chunk)
            elif kind == "reasoning":
                yield from accumulator.reasoning(value, chunk)
            elif kind == "tool_call":
                yield accumulator.tool_call(value, chunk)
            elif kind == "media":
                media.append(value)

        for citation in unique(extract_citations(candidate), seen_citations):
            yield accumulator.citation(citation, chunk)
        if candidate is not None:
            finish = map_finish_reason(candidate.finish_reason) or finish
            logprobs.extend(to_logprobs(candidate.logprobs_result) or [])
        if chunk.usage_metadata is not None:
            yield accumulator.record_usage(to_usage(chunk.usage_metadata), chunk)
        accumulator.response_id = chunk.response_id or accumulator.response_id

    # A tool call outranks a plain "stop", but not a truncation or a block.
    if finish is not None and not (finish == "stop" and accumulator.finish_reason == "tool_calls"):
        accumulator.finish_reason = finish
    accumulator.logprobs = logprobs or None
    if native_parts:
        accumulator.provider_content = native_content_dump(types.Content(role=MODEL_ROLE, parts=native_parts))

    for event in accumulator.finish(last_chunk):
        if event.response is not None:
            event.response.media = media
        yield event
