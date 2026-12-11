"""
Maps a GenerationRequest onto the arguments of ``ollama.Client.chat``.

Only parameters the caller actually set are sent, so Ollama's own defaults
(and each model's Modelfile) apply otherwise.
"""

from typing import Any, Optional, Union

from utils.logging import get_logger
from core.llm_models.providers.ollama.message_builder import build_messages
from core.llm_models.schemas.request import GenerationRequest
from core.llm_models.structured import json_schema_for

logger = get_logger("OllamaRequestBuilder")

JSON_FORMAT: str = "json"
# Arguments of ``chat`` that are not runtime options; everything else in
# ``request.options`` (num_ctx, mirostat, min_p, ...) belongs in ``options``.
CHAT_ARGUMENTS: frozenset = frozenset({"keep_alive", "think", "format"})
THINK_LEVELS: dict[str, str] = {
    "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high",
}
THINK_OFF: str = "none"
# ``timeout`` stays here: the SDK takes a timeout only when the client is built
# (the shared client_timeout_seconds backstop), not per call.
UNSUPPORTED_FIELDS: tuple[str, ...] = ("logit_bias", "parallel_tool_calls", "service_tier", "cache_prompt", "timeout")


def resolve_think(request: GenerationRequest) -> Optional[Union[bool, str]]:
    """
    Effort names map onto the three levels Ollama knows. Models that only take
    a boolean reject levels; those callers can pass ``options={"think": True}``.
    """
    effort = request.reasoning
    if effort is None:
        return True if request.return_reasoning else None
    if isinstance(effort, str):
        return False if effort == THINK_OFF else THINK_LEVELS.get(effort, True)
    return effort > 0


def build_options(request: GenerationRequest) -> dict[str, Any]:
    runtime = {
        "temperature": request.temperature, "top_p": request.top_p, "top_k": request.top_k,
        "num_predict": request.max_tokens, "stop": request.stop, "seed": request.seed,
        "presence_penalty": request.presence_penalty, "frequency_penalty": request.frequency_penalty,
    }
    runtime.update({key: value for key, value in request.options.items() if key not in CHAT_ARGUMENTS})
    return {key: value for key, value in runtime.items() if value is not None}


def build_tools(request: GenerationRequest) -> list[Any]:
    """Declared functions in Ollama's shape, then native tools untouched."""
    if request.tool_choice is not None and request.tool_choice.mode != "auto":
        if request.tool_choice.mode == "none":
            return []
        logger.debug("Ollama has no tool_choice; the model decides whether to call tools.")
    functions = [
        {"type": "function", "function": {
            "name": tool.name, "description": tool.description, "parameters": tool.parameters,
        }}
        for tool in request.tools
    ]
    return functions + list(request.native_tools)


def build_format(request: GenerationRequest) -> Optional[Union[str, dict]]:
    if request.structure is not None:
        return json_schema_for(request.structure) or JSON_FORMAT
    return JSON_FORMAT if request.wants_json else None


def build_chat_args(request: GenerationRequest) -> dict[str, Any]:
    ignored = [name for name in UNSUPPORTED_FIELDS if getattr(request, name)]
    if ignored:
        logger.debug(f"Ollama ignores: {', '.join(ignored)}.")

    arguments: dict[str, Any] = {
        "model": request.model,
        "messages": build_messages(request),
        "stream": request.stream,
        "tools": build_tools(request),
        "options": build_options(request),
        "format": build_format(request),
        "think": resolve_think(request),
        "logprobs": request.logprobs,
        "top_logprobs": request.top_logprobs,
    }
    arguments.update({key: value for key, value in request.options.items() if key in CHAT_ARGUMENTS})
    return {key: value for key, value in arguments.items() if value not in (None, [], {})}
