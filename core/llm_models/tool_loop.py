"""
Automatic tool execution.

When a module's ``tools`` contains Python callables, the model's tool calls are
run and their results sent back until the model produces a final answer. Tools
declared without a callable are left for the caller: the response comes back
with ``tool_calls`` set and ``finish_reason == "tool_calls"``.
"""

import json
from dataclasses import replace
from typing import Any, Callable

from utils.logging import get_logger
from core.llm_models.schemas.content import Message, ToolCall, ToolResult
from core.llm_models.schemas.request import GenerationRequest
from core.llm_models.schemas.results import LLMResponse

logger = get_logger("ToolLoop")


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)


def execute_tool_call(call: ToolCall, handlers: dict[str, Callable[..., Any]]) -> ToolResult:
    """
    Runs one tool. A failing tool is reported to the model as an error result
    rather than raised, so the model can recover or explain.
    """
    try:
        output = handlers[call.name](**call.arguments)
        return ToolResult(tool_call_id=call.id, name=call.name, content=_stringify(output))
    except Exception as error:
        logger.warning(f"Tool '{call.name}' raised {type(error).__name__}.")
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            content=f"{type(error).__name__}: {error}",
            is_error=True,
        )


def can_auto_execute(response: LLMResponse, handlers: dict[str, Callable[..., Any]]) -> bool:
    """True only when every requested tool has a local handler."""
    return bool(response.tool_calls) and all(call.name in handlers for call in response.tool_calls)


def run_tool_loop(
    invoke: Callable[[GenerationRequest], LLMResponse],
    request: GenerationRequest,
) -> LLMResponse:
    """
    Calls ``invoke`` and keeps answering the model's tool calls until it stops
    asking, a tool has no handler, or ``max_tool_rounds`` is reached. The
    returned response carries the usage of every round combined.
    """
    response = invoke(request)
    usage = response.usage
    rounds = 0

    while can_auto_execute(response, request.tool_handlers) and rounds < request.max_tool_rounds:
        rounds += 1
        results = [execute_tool_call(call, request.tool_handlers) for call in response.tool_calls]
        assistant_turn = response.message or Message(role="assistant", content=list(response.tool_calls))
        request = replace(
            request,
            messages=[*request.messages, assistant_turn, Message(role="tool", content=results)],
        )
        response = invoke(request)
        usage = usage + response.usage

    if rounds:
        response.usage = usage
    return response
