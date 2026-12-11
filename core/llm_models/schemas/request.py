"""
The fully resolved, provider-neutral description of one generation.

``core.llm_models.request_resolver`` builds a GenerationRequest from a prompt
module plus call-time overrides; a provider's request builder turns it into SDK
arguments. Providers never read the module directly, so the precedence rules
live in exactly one place.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

from core.llm_models.schemas.content import Message
from core.llm_models.schemas.tools import ToolChoice, ToolDefinition

# ``None`` everywhere below means "not set": the provider's own default applies
# and the parameter is left out of the SDK call entirely.


@dataclass
class GenerationRequest:
    # Target
    model: str
    messages: list[Message]
    system: str | None = None
    module_name: str = "Module"

    # Output shape
    structure: Any = None
    response_mime_type: str | None = None
    stream: bool = False
    candidate_count: int | None = None

    # Sampling
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    stop: list[str] | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None

    # Reasoning: an effort name ("low", "high", ...) or a token budget.
    reasoning: int | str | None = None
    return_reasoning: bool = False

    # Tools
    tools: list[ToolDefinition] = field(default_factory=list)
    native_tools: list[Any] = field(default_factory=list)
    tool_handlers: dict[str, Callable[..., Any]] = field(default_factory=dict)
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    max_tool_rounds: int = 8

    # Prompt caching
    cache_prompt: bool | str = False
    cache_key: str | None = None
    cached_content: str | None = None

    # Provider features
    service_tier: str | None = None
    safety_settings: Any = None
    return_citations: bool | None = None
    search_domain_filter: list[str] | None = None
    search_recency_filter: str | None = None
    user: str | None = None
    metadata: dict[str, str] | None = None

    # Transport
    timeout: float | None = None
    max_attempts: int = 3

    # Anything the neutral fields do not model, merged into the SDK call last.
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def wants_json(self) -> bool:
        """True when the caller asked for JSON without supplying a schema."""
        return self.structure is None and self.response_mime_type == "application/json"

    def option(self, name: str, default: Any = None) -> Any:
        return self.options.get(name, default)
