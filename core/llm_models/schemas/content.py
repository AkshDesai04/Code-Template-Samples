"""
Provider-neutral conversation content.

Every provider speaks a different dialect for the same ideas: a turn, a piece
of text, an attached image, a tool call and its result. These models are the
single vocabulary the rest of the codebase uses; each provider subpackage
translates them to and from its SDK.
"""

import base64
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

MediaKind = Literal["image", "audio", "video", "document"]
Role = Literal["system", "user", "assistant", "tool"]

MIME_PREFIX_TO_KIND: dict[str, MediaKind] = {
    "image/": "image",
    "audio/": "audio",
    "video/": "video",
}


def kind_for_mime(mime_type: str) -> MediaKind:
    """Maps a MIME type onto a media kind; anything unrecognised is a document."""
    lowered = (mime_type or "").lower()
    for prefix, kind in MIME_PREFIX_TO_KIND.items():
        if lowered.startswith(prefix):
            return kind
    return "document"


class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class MediaPart(BaseModel):
    """
    An image, audio clip, video or document attached to a message.

    Exactly one source carries the payload: inline base64 ``data``, a remote
    ``url`` the provider fetches itself, a provider-side ``file_id`` from that
    provider's Files API, or a ``native`` SDK object (never serialised).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: MediaKind
    mime_type: str | None = None
    data: str | None = Field(default=None, repr=False, description="Base64-encoded payload.")
    url: str | None = None
    file_id: str | None = None
    name: str | None = None
    native: Any = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def _require_single_source(self) -> "MediaPart":
        sources = [self.data, self.url, self.file_id, self.native]
        if sum(source is not None for source in sources) != 1:
            raise ValueError("MediaPart needs exactly one of: data, url, file_id, native.")
        return self

    @classmethod
    def from_bytes(cls, data: bytes, mime_type: str, name: str | None = None) -> "MediaPart":
        if not data:
            raise ValueError("Cannot build a MediaPart from empty bytes.")
        encoded = base64.standard_b64encode(data).decode("ascii")
        return cls(type=kind_for_mime(mime_type), mime_type=mime_type, data=encoded, name=name)

    def to_bytes(self) -> bytes:
        if self.data is None:
            raise ValueError("This MediaPart has no inline data to decode.")
        return base64.b64decode(self.data)

    def data_url(self) -> str:
        """Returns the inline payload as a ``data:`` URL, or the remote URL."""
        if self.data is not None:
            return f"data:{self.mime_type or 'application/octet-stream'};base64,{self.data}"
        if self.url is not None:
            return self.url
        raise ValueError("This MediaPart has neither inline data nor a URL.")


class ToolCall(BaseModel):
    """A model's request to run one tool."""

    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """The outcome of one tool call, sent back to the model."""

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str | None = None
    content: str | list[Union[TextPart, MediaPart]] = ""
    is_error: bool = False


ContentPart = Annotated[
    Union[TextPart, MediaPart, ToolCall, ToolResult],
    Field(discriminator="type"),
]


class Message(BaseModel):
    """
    One turn of a conversation.

    ``provider_content`` holds the provider's own representation of an
    assistant turn (thinking blocks, thought signatures, reasoning items).
    When the same provider sees the message again it replays that verbatim,
    which is what keeps multi-step tool use valid on reasoning models. Other
    providers ignore it and use ``content``.
    """

    role: Role
    content: str | list[ContentPart] = ""
    name: str | None = None
    provider: str | None = None
    provider_content: Any = Field(default=None, repr=False)

    @property
    def parts(self) -> list[Any]:
        """The content as a list of parts, whichever way it was written."""
        if isinstance(self.content, str):
            return [TextPart(text=self.content)] if self.content else []
        return list(self.content)

    @property
    def text(self) -> str:
        return "".join(part.text for part in self.parts if isinstance(part, TextPart))

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [part for part in self.parts if isinstance(part, ToolCall)]

    @property
    def tool_results(self) -> list[ToolResult]:
        return [part for part in self.parts if isinstance(part, ToolResult)]

    @property
    def media(self) -> list[MediaPart]:
        return [part for part in self.parts if isinstance(part, MediaPart)]

    def replay_for(self, provider: str) -> Any:
        """Returns provider_content when it was produced by ``provider``."""
        return self.provider_content if self.provider == provider else None
