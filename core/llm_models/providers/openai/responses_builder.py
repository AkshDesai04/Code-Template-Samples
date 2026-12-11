"""
GenerationRequest -> ``client.responses.create`` keyword arguments.

The Responses API has no ``stop``, ``seed``, penalties, ``logit_bias`` or
``n``; those neutral fields are simply not sent on this path.
"""

import inspect
from functools import lru_cache
from typing import Any, Optional

from core.llm_models.providers.openai.model_rules import is_reasoning_model, reasoning_effort
from core.llm_models.providers.openai.responses_input import build_input
from core.llm_models.providers.openai.structured_formats import responses_text_format
from core.llm_models.schemas import GenerationRequest, ToolChoice, ToolDefinition

# Neutral request field -> Responses API parameter, sent only when set.
PASSTHROUGH_FIELDS: dict[str, str] = {
    "max_tokens": "max_output_tokens",
    "temperature": "temperature",
    "top_p": "top_p",
    "top_logprobs": "top_logprobs",
    "parallel_tool_calls": "parallel_tool_calls",
    "service_tier": "service_tier",
    "cache_key": "prompt_cache_key",
    "metadata": "metadata",
    "user": "safety_identifier",
    "timeout": "timeout",
}
REASONING_SUMMARY: str = "auto"
# Output-text logprobs are only returned when explicitly included.
LOGPROBS_INCLUDE: str = "message.output_text.logprobs"


@lru_cache(maxsize=1)
def known_create_parameters() -> frozenset:
    from openai.resources.responses import Responses

    return frozenset(inspect.signature(Responses.create).parameters)


def encode_tool(tool: ToolDefinition) -> dict:
    # Responses treats an omitted ``strict`` as true, which would reject the
    # ordinary (non-strict) schemas callables produce; say false explicitly.
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
        "strict": bool(tool.strict),
    }


def encode_tool_choice(choice: Optional[ToolChoice]) -> Any:
    if choice is None:
        return None
    if choice.mode == "tool":
        return {"type": "function", "name": choice.name}
    return choice.mode


def reasoning_config(request: GenerationRequest) -> Optional[dict]:
    if not is_reasoning_model(request.model):
        return None
    config: dict = {}
    effort = reasoning_effort(request)
    if effort is not None:
        config["effort"] = effort
    if request.return_reasoning:
        config["summary"] = REASONING_SUMMARY
    return config or None


def merge_options(kwargs: dict, options: dict) -> None:
    """
    Merges the caller's provider options last. Dict values (``text``,
    ``reasoning``) are merged key by key so ``{"text": {"verbosity": "low"}}``
    keeps the structured-output format; unknown names go to ``extra_body``.
    """
    known = known_create_parameters()
    for name, value in options.items():
        target = kwargs if name in known else kwargs.setdefault("extra_body", {})
        if isinstance(value, dict) and isinstance(target.get(name), dict):
            target[name] = {**target[name], **value}
        else:
            target[name] = value


def build_responses_kwargs(request: GenerationRequest) -> dict:
    kwargs: dict = {"model": request.model, "input": build_input(request.messages)}
    if request.system:
        kwargs["instructions"] = request.system

    for field_name, parameter in PASSTHROUGH_FIELDS.items():
        value = getattr(request, field_name)
        if value is not None:
            kwargs[parameter] = value

    reasoning = reasoning_config(request)
    if reasoning is not None:
        kwargs["reasoning"] = reasoning
    if request.logprobs:
        kwargs["include"] = [LOGPROBS_INCLUDE]

    tools = [encode_tool(tool) for tool in request.tools] + list(request.native_tools)
    if tools:
        kwargs["tools"] = tools
        tool_choice = encode_tool_choice(request.tool_choice)
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
    else:
        kwargs.pop("parallel_tool_calls", None)

    text_format = responses_text_format(request)
    if text_format is not None:
        kwargs["text"] = {"format": text_format}
    if request.stream:
        kwargs["stream"] = True

    merge_options(kwargs, request.options)
    return kwargs
