"""
Classification of a Gemini response Part, shared by the full-response and the
streaming handlers so both read the model's output identically.
"""

import uuid
from typing import Any, Literal, Optional

from google.genai import types

from core.llm_models.providers.gemini import media_handler
from core.llm_models.providers.gemini.contents import GENERATED_ID_PREFIX
from core.llm_models.schemas import ToolCall, Usage

PartKind = Literal["text", "reasoning", "tool_call", "media", "skip"]
CODE_BLOCK_TEMPLATE: str = "\n```{language}\n{body}\n```\n"
CODE_OUTPUT_LANGUAGE: str = "output"
GENERATED_ID_LENGTH: int = 12


def tool_call(function_call: types.FunctionCall) -> ToolCall:
    """Gemini omits call ids on the Developer API, so one is minted (and never sent back)."""
    call_id = function_call.id or f"{GENERATED_ID_PREFIX}{uuid.uuid4().hex[:GENERATED_ID_LENGTH]}"
    return ToolCall(id=call_id, name=function_call.name or "", arguments=dict(function_call.args or {}))


def _code_text(part: types.Part) -> Optional[str]:
    """Code-execution parts are surfaced as fenced blocks inside the answer text."""
    if part.executable_code is not None:
        language = part.executable_code.language
        name = language.value.lower() if language is not None else ""
        return CODE_BLOCK_TEMPLATE.format(language=name, body=part.executable_code.code or "")
    if part.code_execution_result is not None:
        return CODE_BLOCK_TEMPLATE.format(language=CODE_OUTPUT_LANGUAGE, body=part.code_execution_result.output or "")
    return None


def classify(part: types.Part) -> tuple[PartKind, Any]:
    if part.function_call is not None:
        return "tool_call", tool_call(part.function_call)
    if part.text:
        return ("reasoning" if part.thought else "text"), part.text
    code = _code_text(part)
    if code is not None:
        return "text", code
    media = None if part.thought else media_handler.from_part(part)
    return ("media", media) if media is not None else ("skip", None)


def candidate_parts(candidate: Optional[types.Candidate]) -> list[types.Part]:
    content = candidate.content if candidate is not None else None
    return list(content.parts or []) if content is not None else []


def to_usage(metadata: Optional[types.GenerateContentResponseUsageMetadata]) -> Usage:
    """
    Gemini's prompt count includes cached tokens and excludes tool-use prompt
    tokens; its candidate count excludes thinking. Both are billed, as input and
    output respectively, so they are folded in here.
    """
    if metadata is None:
        return Usage()
    prompt = metadata.prompt_token_count or 0
    cached = metadata.cached_content_token_count or 0
    thoughts = metadata.thoughts_token_count or 0
    return Usage(
        input_tokens=max(prompt - cached, 0) + (metadata.tool_use_prompt_token_count or 0),
        cached_tokens=cached,
        output_tokens=(metadata.candidates_token_count or 0) + thoughts,
        reasoning_tokens=thoughts,
    )


def to_logprobs(result: Optional[types.LogprobsResult]) -> Optional[list[dict]]:
    """Flattens Gemini's chosen/top candidate lists into one entry per token."""
    if result is None or not result.chosen_candidates:
        return None
    top = result.top_candidates or []
    return [
        {
            "token": chosen.token,
            "logprob": chosen.log_probability,
            "top_logprobs": [
                {"token": item.token, "logprob": item.log_probability}
                for item in (top[index].candidates or [] if index < len(top) else [])
            ],
        }
        for index, chosen in enumerate(result.chosen_candidates)
    ]
