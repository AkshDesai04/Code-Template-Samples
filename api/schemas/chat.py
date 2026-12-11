"""
The ``/v1/chat`` (and ``/v1/tokens/count``) request body.

Everything a client may influence is listed here explicitly with bounds;
``extra="forbid"`` means anything else (``prompt_path``, ``timeout``,
``max_retries``, ``api_key``, ``base_url``, ...) is rejected rather than
silently passed through to the prompt module. Settings-dependent caps (message
count, tool count, max_tokens) are enforced in ``api.services.policy``.
"""

from typing import Annotated, Any, Literal, Union

from pydantic import Field, model_validator

from api.schemas.content import MAX_TEXT_CHARS, TOOL_NAME_PATTERN, StrictModel, WireMessage

MAX_MODEL_NAME_CHARS: int = 200
MAX_FALLBACK_MODELS: int = 5
MAX_STOP_SEQUENCES: int = 8
MAX_STOP_CHARS: int = 256
MAX_HARD_MESSAGES: int = 1000
MAX_HARD_TOOLS: int = 256
MAX_DESCRIPTION_CHARS: int = 8192
MAX_REASONING_BUDGET: int = 1_000_000

ModelName = Annotated[str, Field(min_length=1, max_length=MAX_MODEL_NAME_CHARS)]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
CacheTtl = Literal["5m", "1h"]


class WireToolDefinition(StrictModel):
    """A function the client executes itself; the server never runs tools."""

    name: str = Field(pattern=TOOL_NAME_PATTERN)
    description: str = Field(default="", max_length=MAX_DESCRIPTION_CHARS)
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    strict: bool | None = None


class WireToolChoice(StrictModel):
    mode: Literal["auto", "none", "required", "tool"] = "auto"
    name: str | None = Field(default=None, pattern=TOOL_NAME_PATTERN)

    @model_validator(mode="after")
    def _name_with_tool_mode(self) -> "WireToolChoice":
        if (self.mode == "tool") != (self.name is not None):
            raise ValueError("tool_choice.name is required with mode 'tool' and only then.")
        return self


class ChatRequest(StrictModel):
    # Model selection: ``model`` alone, ``models`` as a fallback chain, or neither for DEFAULT_MODEL.
    model: ModelName | None = None
    models: list[ModelName] | None = Field(default=None, max_length=MAX_FALLBACK_MODELS)

    # Input
    messages: list[WireMessage] = Field(default_factory=list, max_length=MAX_HARD_MESSAGES)
    prompt: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    system_prompt: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)

    # Sampling
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=1000)
    max_tokens: int | None = Field(default=None, ge=1)
    stop: list[Annotated[str, Field(min_length=1, max_length=MAX_STOP_CHARS)]] | None = Field(
        default=None, max_length=MAX_STOP_SEQUENCES
    )
    seed: int | None = None
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    candidate_count: int | None = Field(default=None, ge=1)

    # Reasoning: an effort name or a token budget.
    reasoning: Union[ReasoningEffort, Annotated[int, Field(ge=0, le=MAX_REASONING_BUDGET)], None] = None
    return_reasoning: bool = False

    # Output shape: free text, any JSON, or JSON matching a JSON schema.
    response_format: Union[Literal["none", "json"], dict[str, Any], None] = None

    # Tools
    tools: list[WireToolDefinition] = Field(default_factory=list, max_length=MAX_HARD_TOOLS)
    tool_choice: Union[Literal["auto", "none", "required"], WireToolChoice, None] = None
    parallel_tool_calls: bool | None = None
    native_tools: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_HARD_TOOLS)

    # Caching, streaming, escape hatch
    cache_prompt: bool | CacheTtl = False
    stream: bool = False
    provider_options: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _require_input(self) -> "ChatRequest":
        if not self.messages and not self.prompt:
            raise ValueError("Provide 'prompt', 'messages', or both.")
        if self.model is not None and self.models:
            raise ValueError("Use either 'model' or 'models', not both.")
        return self
