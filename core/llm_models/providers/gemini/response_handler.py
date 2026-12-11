"""
GenerateContentResponse -> LLMResponse.

Only the first candidate becomes the response (``raw`` keeps the others). The
model's own Content is stored, serialised, on the assistant message so the next
turn can replay it with its thought signatures intact.
"""

from collections import defaultdict
from typing import Any, Optional

from google.genai import types

from core.llm_models.providers.gemini.citations import extract_citations
from core.llm_models.providers.gemini.contents import native_content_dump
from core.llm_models.providers.gemini.parts import candidate_parts, classify, to_logprobs, to_usage
from core.llm_models.reasoning import join_reasoning
from core.llm_models.schemas import FinishReason, LLMResponse, Message, TextPart

PROVIDER_NAME: str = "google"
MODEL_ROLE: str = "model"

# Keyed by the enum's string value: newer SDKs add members (the IMAGE_* family)
# that older pins lack, and a string key never fails to import.
FINISH_REASONS: dict[str, FinishReason] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "IMAGE_SAFETY": "content_filter",
    "IMAGE_PROHIBITED_CONTENT": "content_filter",
    "IMAGE_RECITATION": "content_filter",
}
DEFAULT_FINISH_REASON: FinishReason = "other"


def map_finish_reason(reason: Any) -> Optional[FinishReason]:
    """None when the candidate has not finished (mid-stream chunks)."""
    if reason is None:
        return None
    return FINISH_REASONS.get(getattr(reason, "value", reason), DEFAULT_FINISH_REASON)


def prompt_blocked(response: types.GenerateContentResponse) -> bool:
    feedback = response.prompt_feedback
    return feedback is not None and feedback.block_reason is not None


def first_candidate(response: types.GenerateContentResponse) -> Optional[types.Candidate]:
    return response.candidates[0] if response.candidates else None


def parse_response(response: types.GenerateContentResponse) -> LLMResponse:
    candidate = first_candidate(response)
    parts = candidate_parts(candidate)
    collected: defaultdict[str, list] = defaultdict(list)
    for part in parts:
        kind, value = classify(part)
        collected[kind].append(value)

    text = "".join(collected["text"])
    tool_calls = collected["tool_call"]
    finish = map_finish_reason(candidate.finish_reason if candidate else None) or "stop"
    if prompt_blocked(response):
        finish = "content_filter"
    elif tool_calls and finish == "stop":
        finish = "tool_calls"

    native = native_content_dump(types.Content(role=MODEL_ROLE, parts=parts)) if parts else None
    return LLMResponse(
        text=text,
        reasoning=join_reasoning(collected["reasoning"]),
        tool_calls=tool_calls,
        citations=extract_citations(candidate),
        media=collected["media"],
        logprobs=to_logprobs(candidate.logprobs_result) if candidate else None,
        usage=to_usage(response.usage_metadata),
        finish_reason=finish,
        provider=PROVIDER_NAME,
        response_id=response.response_id,
        message=Message(
            role="assistant",
            content=([TextPart(text=text)] if text else []) + tool_calls,
            provider=PROVIDER_NAME,
            provider_content=native,
        ),
        raw=response,
    )
