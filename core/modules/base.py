from typing import Any, Literal

from pydantic import BaseModel, Field

from core.llm_models.schemas.content import Message

# Default Configuration Values
DEFAULT_MODELS: list[str] = [
    "gemini/gemini-2.5-pro",
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-flash-lite",
]
DEFAULT_RESPONSE_MIME_TYPE: str | None = None
DEFAULT_STREAM: bool = False
DEFAULT_CANDIDATE_COUNT: int = 1
DEFAULT_RETURN_CITATIONS: bool = True
DEFAULT_MAX_TOOL_ROUNDS: int = 8
DEFAULT_MAX_RETRIES: int = 3

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class Base(BaseModel):
    """
    The configuration of one LLM call. Subclass it per prompt.

    A field left at ``None`` is not sent, so the provider's own default
    applies. That matters for sampling: several current models reject
    ``temperature`` / ``top_p`` / ``top_k`` outright, so they are opt-in.
    """

    # Core
    prompt: str | None = None
    system_prompt: str | None = None
    structure: Any | None = None

    # Conversation history sent before ``prompt``. Leave empty for single-turn.
    messages: list[Message] | None = None

    # Model Selection. Canonical form is "provider/model"; see PROVIDER_ALIASES
    # in core/llm_models/model_names.py for the accepted prefixes.
    model: str | None = None
    models: list[str] = Field(default_factory=lambda: list(DEFAULT_MODELS))

    # Generation
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    reasoning_budget: int | ReasoningEffort | None = None
    return_reasoning: bool = False

    # Penalties & Sampling
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    seed: int | None = None
    stop_sequences: list[str] | None = None
    logit_bias: dict[str, float] | None = None

    # Response
    response_mime_type: str | None = DEFAULT_RESPONSE_MIME_TYPE
    stream: bool = DEFAULT_STREAM

    # Logging / Debugging
    logprobs: bool | None = None
    top_logprobs: int | None = None

    # Tools. Entries may be ToolDefinition, a callable, a Pydantic model class,
    # or a provider-native tool (web search, code execution, ...).
    tools: Any | None = None
    tool_choice: Any | None = None
    parallel_tool_calls: bool | None = None
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS

    # Prompt caching. ``cache_prompt`` is True or a TTL ("5m", "1h");
    # ``cached_content`` names an existing provider-side cache.
    cache_prompt: bool | str = False
    cache_key: str | None = None
    cached_content: str | None = None

    # Provider Features
    service_tier: str | None = None
    candidate_count: int = DEFAULT_CANDIDATE_COUNT
    safety_settings: Any | None = None
    user: str | None = None
    metadata: dict[str, str] | None = None

    # Search / Retrieval
    return_citations: bool = DEFAULT_RETURN_CITATIONS
    search_domain_filter: list[str] | None = None
    search_recency_filter: str | None = None

    # Transport. ``max_retries`` is the total number of attempts.
    timeout: float | None = None
    max_retries: int = DEFAULT_MAX_RETRIES

    # Escape hatch: provider-specific arguments merged into the SDK call as-is.
    provider_options: dict[str, Any] = Field(default_factory=dict)
