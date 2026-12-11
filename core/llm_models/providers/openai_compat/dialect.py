"""
How one OpenAI-compatible server differs from another.

OpenAI, vLLM and Perplexity all speak the Chat Completions protocol, but not
identically. A ChatDialect captures those differences as data so the shared
request builder and response parser need no per-provider branches.
"""

from dataclasses import dataclass, field

ALL_MEDIA: frozenset = frozenset({"image", "audio", "video", "document"})


@dataclass(frozen=True)
class ChatDialect:
    # The provider name reported on responses and errors.
    provider: str

    # OpenAI renamed max_tokens to max_completion_tokens; most compatible
    # servers still expect the old name.
    max_tokens_field: str = "max_tokens"

    # Media kinds the server accepts natively. Others are converted locally.
    supported_media: frozenset = frozenset({"image"})

    # Whether reasoning_effort is understood.
    supports_reasoning_effort: bool = False

    # Whether a final usage chunk can be requested on streams.
    supports_stream_usage: bool = True

    # Open models often reason inline inside <think> tags.
    split_think_tags: bool = False

    # Neutral request fields that have no Chat Completions parameter and must
    # travel in extra_body, mapped to the name the server expects.
    extra_body_fields: dict = field(default_factory=dict)
