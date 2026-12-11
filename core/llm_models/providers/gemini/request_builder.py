"""
GenerationRequest -> (contents, GenerateContentConfig).

Every neutral field maps onto its GenerateContentConfig counterpart and is sent
only when set. ``request.options`` is merged last, so any config field the
neutral request does not model (response_modalities, speech_config,
image_config, media_resolution, ...) can still be reached.
"""

from typing import Any, Optional

from google.genai import types

from core.llm_models.errors import InvalidRequestError
from core.llm_models.model_names import strip_provider_prefix
from core.llm_models.providers.gemini.contents import build_contents
from core.llm_models.schemas import GenerationRequest, ToolChoice
from core.llm_models.structured import json_schema_for

PROVIDER_NAME: str = "google"
JSON_MIME_TYPE: str = "application/json"
MILLISECONDS_PER_SECOND: int = 1000

# Gemini's ThinkingLevel tops out at HIGH and has no "off": level-based models
# always think a little. Callers who need thinking disabled on budget-based
# models pass reasoning=0 instead.
THINKING_LEVELS: dict[str, str] = {
    "none": "MINIMAL",
    "minimal": "MINIMAL",
    "low": "LOW",
    "medium": "MEDIUM",
    "high": "HIGH",
    "xhigh": "HIGH",
    "max": "HIGH",
}

TOOL_CHOICE_MODES: dict[str, str] = {"auto": "AUTO", "none": "NONE", "required": "ANY", "tool": "ANY"}

# Neutral request field -> GenerateContentConfig field, copied when not None.
DIRECT_FIELDS: dict[str, str] = {
    "system": "system_instruction",
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "max_tokens": "max_output_tokens",
    "stop": "stop_sequences",
    "seed": "seed",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "logprobs": "response_logprobs",
    "top_logprobs": "logprobs",
    "safety_settings": "safety_settings",
    "cached_content": "cached_content",
    "service_tier": "service_tier",
}


def thinking_config(request: GenerationRequest) -> Optional[types.ThinkingConfig]:
    """An int is a token budget (0 disables, -1 is dynamic); a string is an effort level."""
    if request.reasoning is None and not request.return_reasoning:
        return None
    settings: dict[str, Any] = {"include_thoughts": True} if request.return_reasoning else {}
    if request.reasoning is None:
        return types.ThinkingConfig(**settings)
    if isinstance(request.reasoning, int):
        return types.ThinkingConfig(thinking_budget=request.reasoning, **settings)

    level = THINKING_LEVELS.get(str(request.reasoning).lower())
    if level is None:
        raise InvalidRequestError(
            f"Unknown reasoning effort '{request.reasoning}'. Use one of {sorted(THINKING_LEVELS)} or a token budget.",
            provider=PROVIDER_NAME,
        )
    return types.ThinkingConfig(thinking_level=level, **settings)


def tools(request: GenerationRequest) -> list[Any]:
    """Declared functions plus native tools, which pass through untouched."""
    declared = [
        types.FunctionDeclaration(name=tool.name, description=tool.description, parameters_json_schema=tool.parameters)
        for tool in request.tools
    ]
    functions = [types.Tool(function_declarations=declared)] if declared else []
    return functions + list(request.native_tools)


def tool_config(choice: Optional[ToolChoice]) -> Optional[types.ToolConfig]:
    if choice is None:
        return None
    allowed = [choice.name] if choice.mode == "tool" and choice.name else None
    return types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
        mode=TOOL_CHOICE_MODES[choice.mode], allowed_function_names=allowed,
    ))


def output_format(request: GenerationRequest) -> dict[str, Any]:
    """A schema is sent as JSON Schema so Pydantic's $defs/$ref survive intact."""
    if request.structure is None:
        return {"response_mime_type": request.response_mime_type}
    return {"response_mime_type": JSON_MIME_TYPE, "response_json_schema": json_schema_for(request.structure)}


def build_config(request: GenerationRequest, vertex: bool) -> types.GenerateContentConfig:
    config: dict[str, Any] = {
        target: getattr(request, source) for source, target in DIRECT_FIELDS.items()
    }
    config.update(output_format(request))
    config["thinking_config"] = thinking_config(request)
    config["tools"] = tools(request) or None
    config["tool_config"] = tool_config(request.tool_choice)
    # Callable tools are executed by the shared tool loop, never by the SDK.
    config["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
    if request.candidate_count and request.candidate_count > 1:
        config["candidate_count"] = request.candidate_count
    if request.timeout is not None:
        config["http_options"] = types.HttpOptions(timeout=int(request.timeout * MILLISECONDS_PER_SECOND))
    if vertex:
        # Labels are a Vertex AI billing feature; the Developer API rejects them.
        config["labels"] = request.metadata

    settings = {key: value for key, value in config.items() if value is not None}
    settings.update(request.options)
    return types.GenerateContentConfig(**settings)


def build_request(request: GenerationRequest, client: Any, vertex: bool) -> dict[str, Any]:
    """The keyword arguments for ``client.models.generate_content[_stream]``."""
    return {
        "model": strip_provider_prefix(request.model),
        "contents": build_contents(request.messages, client),
        "config": build_config(request, vertex),
    }
