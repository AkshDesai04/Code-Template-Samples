"""
Provider-neutral results: what a generation, a stream or a lookup returns.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.llm_models.schemas.content import MediaPart, Message, ToolCall

FinishReason = Literal[
    "stop",            # the model finished on its own
    "length",          # max_tokens was reached
    "tool_calls",      # the model is waiting for tool results
    "content_filter",  # a safety system blocked the output
    "refusal",         # the model declined
    "pause",           # a long server-side turn paused; resend to continue
    "other",
]
StreamEventType = Literal["text", "reasoning", "tool_call", "citation", "usage", "done"]


class Usage(BaseModel):
    """
    Token accounting, normalised so the fields mean the same thing everywhere:
    ``input_tokens`` excludes cached tokens, which are reported separately.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cached_tokens + self.cache_write_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )


class Citation(BaseModel):
    """A source the model grounded part of its answer on."""

    url: str | None = None
    title: str | None = None
    cited_text: str | None = None
    start_index: int | None = None
    end_index: int | None = None


class LLMResponse(BaseModel):
    """The complete, normalised outcome of one generation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    text: str = ""
    parsed: Any = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    media: list[MediaPart] = Field(default_factory=list)
    logprobs: Any = None
    usage: Usage = Field(default_factory=Usage)
    finish_reason: FinishReason = "stop"
    model: str = ""
    provider: str = ""
    response_id: str | None = None
    message: Message | None = None
    raw: Any = Field(default=None, exclude=True, repr=False)

    @property
    def is_empty(self) -> bool:
        return not (self.text or self.parsed is not None or self.tool_calls or self.media)


class StreamEvent(BaseModel):
    """
    One increment of a streamed generation.

    ``text`` and ``reasoning`` events carry a delta in ``text``. The final
    event is always ``done`` and carries the assembled ``response``. ``raw`` is
    the SDK chunk that produced the event, for callers that need it.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: StreamEventType
    text: str = ""
    tool_call: ToolCall | None = None
    citation: Citation | None = None
    usage: Usage | None = None
    response: LLMResponse | None = None
    raw: Any = Field(default=None, exclude=True, repr=False)


class ModelInfo(BaseModel):
    """A model a provider reports as available."""

    id: str
    provider: str
    display_name: str | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class FileReference(BaseModel):
    """A file stored with a provider's Files API."""

    id: str
    provider: str
    name: str | None = None
    mime_type: str | None = None
    size_bytes: int | None = None
    uri: str | None = None


class Transcription(BaseModel):
    text: str
    language: str | None = None
    duration_seconds: float | None = None
    segments: list[dict[str, Any]] = Field(default_factory=list)
