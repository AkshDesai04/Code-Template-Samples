"""
Turns a GenerationRequest into keyword arguments for ``messages.create``.

A field is sent only when the request sets it, so the API's own defaults apply
otherwise. Model-dependent choices come from ``model_traits``; ``options`` are
merged last so callers can reach anything not modelled here (``betas``,
``container``, ``mcp_servers``, ``context_management``, ``speed``, ...).
"""

import json
from typing import Any, Optional

from utils.logging import get_logger
from core.llm_models.errors import InvalidRequestError
from core.llm_models.model_names import strip_provider_prefix
from core.llm_models.providers.anthropic.media_handler import PROVIDER_NAME
from core.llm_models.providers.anthropic.message_builder import build_messages
from core.llm_models.providers.anthropic.model_traits import ModelTraits, traits_for
from core.llm_models.providers.anthropic.thinking import plan_thinking
from core.llm_models.schemas.request import GenerationRequest
from core.llm_models.schemas.tools import ToolDefinition
from core.llm_models.structured import json_schema_for, strictify_schema

logger = get_logger("AnthropicRequestBuilder")

# max_tokens is mandatory. Non-streaming calls stay well inside the SDK's
# ~10 minute guard; streaming has no such guard, so it gets more room.
DEFAULT_MAX_TOKENS: int = 16_000
DEFAULT_STREAM_MAX_TOKENS: int = 64_000

# Neutral settings the Messages API has no equivalent for. temperature, top_p
# and top_k are among them because API version 2026-10-21 rejects them on
# every model.
UNSUPPORTED_FIELDS: tuple[str, ...] = (
    "temperature", "top_p", "top_k", "seed", "presence_penalty", "frequency_penalty",
    "logit_bias", "logprobs", "top_logprobs", "cached_content", "cache_key",
)
SINGLE_CANDIDATE: int = 1

# JSON-schema keywords structured outputs rejects. The base class still
# validates the answer against the Pydantic model, so the constraint holds.
UNSUPPORTED_SCHEMA_KEYWORDS: frozenset = frozenset({
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "minItems", "maxItems", "uniqueItems",
})
# Keys whose values map names to schemas, where a key is never a keyword.
SCHEMA_NAME_MAPS: frozenset = frozenset({"properties", "$defs", "definitions", "patternProperties"})

JSON_INSTRUCTION: str = "Respond with only a JSON value: no prose and no code fences."
SCHEMA_INSTRUCTION: str = "Respond with only a JSON value matching this JSON schema, with no prose or code fences:\n"
SYSTEM_SEPARATOR: str = "\n\n"

TOOL_CHOICE_TYPES: dict[str, str] = {"auto": "auto", "none": "none", "required": "any", "tool": "tool"}
FORCED_TOOL_CHOICES: frozenset = frozenset({"required", "tool"})

_logged_once: set[str] = set()


def log_once(message: str) -> None:
    """Debug-logs a degradation once per process instead of on every call."""
    if message not in _logged_once:
        _logged_once.add(message)
        logger.debug(message)


def _drop_unsupported(request: GenerationRequest, model: str) -> None:
    dropped = [name for name in UNSUPPORTED_FIELDS if getattr(request, name) is not None]
    if (request.candidate_count or SINGLE_CANDIDATE) > SINGLE_CANDIDATE:
        dropped.append("candidate_count")
    if dropped:
        log_once(f"Not sent to {model} (unsupported by the Messages API): {', '.join(dropped)}.")


def _without_unsupported_keywords(node: Any, names: bool = False) -> Any:
    if isinstance(node, list):
        return [_without_unsupported_keywords(item) for item in node]
    if not isinstance(node, dict):
        return node
    if names:
        return {name: _without_unsupported_keywords(schema) for name, schema in node.items()}
    return {
        key: _without_unsupported_keywords(value, names=key in SCHEMA_NAME_MAPS)
        for key, value in node.items()
        if key not in UNSUPPORTED_SCHEMA_KEYWORDS
    }


def _with_instruction(system: Optional[str], schema: Optional[dict]) -> str:
    instruction = SCHEMA_INSTRUCTION + json.dumps(schema) if schema else JSON_INSTRUCTION
    return SYSTEM_SEPARATOR.join(part for part in (system, instruction) if part)


def _tool(definition: ToolDefinition) -> dict:
    strict = bool(definition.strict)
    tool: dict[str, Any] = {
        "name": definition.name,
        "input_schema": strictify_schema(definition.parameters) if strict else definition.parameters,
    }
    if definition.description:
        tool["description"] = definition.description
    if definition.strict is not None:
        tool["strict"] = strict
    return tool


def _tool_choice(request: GenerationRequest, traits: ModelTraits, model: str) -> Optional[dict]:
    choice = request.tool_choice
    if choice is None and request.parallel_tool_calls is not False:
        return None

    mode = choice.mode if choice is not None else "auto"
    if mode in FORCED_TOOL_CHOICES and not traits.forced_tool_choice:
        log_once(f"{model} rejects forced tool_choice; sending 'auto' instead.")
        mode = "auto"
    payload: dict[str, Any] = {"type": TOOL_CHOICE_TYPES[mode]}
    if mode == "tool":
        if not choice.name:
            raise InvalidRequestError("tool_choice 'tool' needs a tool name.", provider=PROVIDER_NAME)
        payload["name"] = choice.name
    if request.parallel_tool_calls is False and mode != "none":
        payload["disable_parallel_tool_use"] = True
    return payload


def _tool_fields(request: GenerationRequest, traits: ModelTraits, model: str) -> dict:
    # Native tools (web search, code execution, MCP toolsets, ...) go as given.
    tools = [_tool(definition) for definition in request.tools] + list(request.native_tools)
    if not tools:
        return {}
    return {"tools": tools, "tool_choice": _tool_choice(request, traits, model)}


def _metadata(request: GenerationRequest) -> Optional[dict]:
    metadata = dict(request.metadata or {})
    user_id = request.user or metadata.pop("user_id", None)
    if metadata:
        log_once(f"Anthropic metadata only accepts user_id; not sent: {', '.join(sorted(metadata))}.")
    return {"user_id": user_id} if user_id else None


def _cache_control(cache_prompt: bool | str) -> Optional[dict]:
    if not cache_prompt:
        return None
    if isinstance(cache_prompt, str):
        return {"type": "ephemeral", "ttl": cache_prompt}
    return {"type": "ephemeral"}


def build_request_kwargs(request: GenerationRequest) -> dict:
    """The complete SDK arguments for one call, ``options`` merged last."""
    model = strip_provider_prefix(request.model)
    traits = traits_for(model)
    _drop_unsupported(request, model)

    default_max_tokens = DEFAULT_STREAM_MAX_TOKENS if request.stream else DEFAULT_MAX_TOKENS
    plan = plan_thinking(
        request.reasoning, traits, model=model,
        max_tokens=min(request.max_tokens or default_max_tokens, traits.max_output_tokens),
        return_reasoning=request.return_reasoning,
        # A caller-set max_tokens is a spending cap the thinking budget must fit under.
        max_tokens_capped=request.max_tokens is not None,
    )

    system, output_config = request.system, dict(plan.output_config)
    schema = json_schema_for(request.structure) if request.structure is not None else None
    if schema is not None and traits.structured_outputs:
        strict = strictify_schema(_without_unsupported_keywords(schema))
        output_config["format"] = {"type": "json_schema", "schema": strict}
    elif request.structure is not None or request.wants_json:
        # No constrained decoding here: ask in the prompt, the base class parses.
        system = _with_instruction(system, schema)

    # Citations and structured outputs together are a 400.
    cite = bool(request.return_citations) and request.structure is None
    optional: dict[str, Any] = {
        "system": system,
        "thinking": plan.thinking,
        "output_config": output_config or None,
        "stop_sequences": request.stop or None,
        "service_tier": request.service_tier,
        "metadata": _metadata(request),
        "cache_control": _cache_control(request.cache_prompt),
        **_tool_fields(request, traits, model),
    }
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": plan.max_tokens,
        "messages": build_messages(request.messages, cite_documents=cite),
    }
    kwargs.update({key: value for key, value in optional.items() if value is not None})
    kwargs.update(request.options)
    return kwargs
