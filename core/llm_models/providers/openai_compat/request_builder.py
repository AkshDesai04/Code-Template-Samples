"""
GenerationRequest -> ``client.chat.completions.create`` keyword arguments.
"""

import inspect
from functools import lru_cache
from typing import Any, Optional

from core.llm_models.providers.openai_compat.dialect import ChatDialect
from core.llm_models.providers.openai_compat.messages import build_messages
from core.llm_models.schemas import GenerationRequest, ToolChoice, ToolDefinition
from core.llm_models.structured import json_schema_for, schema_name_for

# Neutral request field -> Chat Completions parameter, sent only when set.
PASSTHROUGH_FIELDS: dict[str, str] = {
    "temperature": "temperature",
    "top_p": "top_p",
    "stop": "stop",
    "seed": "seed",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "logit_bias": "logit_bias",
    "logprobs": "logprobs",
    "top_logprobs": "top_logprobs",
    "service_tier": "service_tier",
    "user": "user",
    "timeout": "timeout",
    "cache_key": "prompt_cache_key",
}


@lru_cache(maxsize=1)
def known_create_parameters() -> frozenset:
    """The parameters the installed SDK's ``create`` accepts by name."""
    from openai.resources.chat.completions import Completions

    return frozenset(inspect.signature(Completions.create).parameters)


def encode_tool(tool: ToolDefinition) -> dict:
    function: dict = {"name": tool.name, "description": tool.description, "parameters": tool.parameters}
    if tool.strict is not None:
        function["strict"] = tool.strict
    return {"type": "function", "function": function}


def encode_tool_choice(choice: Optional[ToolChoice]) -> Any:
    if choice is None:
        return None
    if choice.mode == "tool":
        return {"type": "function", "function": {"name": choice.name}}
    return choice.mode


def response_format_for(request: GenerationRequest) -> Optional[dict]:
    """The response_format for the request's structure, or None for free text."""
    schema = json_schema_for(request.structure)
    if schema is not None:
        return {"type": "json_schema", "json_schema": {"name": schema_name_for(request.structure), "schema": schema}}
    if request.structure is not None or request.wants_json:
        return {"type": "json_object"}
    return None


def merge_options(kwargs: dict, options: dict) -> None:
    """
    Merges the caller's provider options last. Anything the SDK does not accept
    as a named parameter (server-specific sampling such as ``min_p`` or
    ``guided_regex``) is routed into ``extra_body`` instead of raising.
    """
    known = known_create_parameters()
    extra_body = dict(kwargs.get("extra_body") or {})

    for name, value in options.items():
        if name == "extra_body":
            extra_body.update(value)
        elif name in known:
            kwargs[name] = value
        else:
            extra_body[name] = value

    if extra_body:
        kwargs["extra_body"] = extra_body


def build_chat_kwargs(request: GenerationRequest, dialect: ChatDialect) -> dict:
    kwargs: dict = {"model": request.model, "messages": build_messages(request, dialect)}

    for field_name, parameter in PASSTHROUGH_FIELDS.items():
        value = getattr(request, field_name)
        if value is not None:
            kwargs[parameter] = value

    if request.max_tokens is not None:
        kwargs[dialect.max_tokens_field] = request.max_tokens
    if request.candidate_count and request.candidate_count > 1:
        kwargs["n"] = request.candidate_count
    if dialect.supports_reasoning_effort and isinstance(request.reasoning, str):
        kwargs["reasoning_effort"] = request.reasoning

    tools = [encode_tool(tool) for tool in request.tools] + list(request.native_tools)
    if tools:
        kwargs["tools"] = tools
        tool_choice = encode_tool_choice(request.tool_choice)
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if request.parallel_tool_calls is not None:
            kwargs["parallel_tool_calls"] = request.parallel_tool_calls

    response_format = response_format_for(request)
    if response_format is not None:
        kwargs["response_format"] = response_format

    if request.stream:
        kwargs["stream"] = True
        if dialect.supports_stream_usage:
            kwargs["stream_options"] = {"include_usage": True}

    extra_body = {
        wire_name: getattr(request, field_name)
        for field_name, wire_name in dialect.extra_body_fields.items()
        if getattr(request, field_name) is not None
    }
    if extra_body:
        kwargs["extra_body"] = extra_body

    merge_options(kwargs, request.options)
    return kwargs
