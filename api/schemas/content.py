"""
Wire format of conversation content.

These mirror ``core.llm_models.schemas.content`` but are stricter, because
they arrive from untrusted clients: unknown fields are rejected, sizes are
bounded, ``MediaPart.native`` (an arbitrary SDK object) does not exist here,
and URLs are checked before anything reaches a provider.
"""

import base64
import binascii
from typing import Annotated, Any, Iterator, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from api.security.urls import UnsafeUrlError, check_embedded_urls, check_public_https_url, looks_like_url
from core.llm_models.schemas import Message

MAX_TEXT_CHARS: int = 2_000_000
MAX_PARTS_PER_MESSAGE: int = 256
MAX_URL_CHARS: int = 2048
MAX_ID_CHARS: int = 512
MAX_NAME_CHARS: int = 256
MIME_PATTERN: str = r"^[A-Za-z0-9][A-Za-z0-9.+-]*/[A-Za-z0-9][A-Za-z0-9.+-]*$"
TOOL_NAME_PATTERN: str = r"^[A-Za-z0-9_.-]{1,128}$"
PROVIDER_NAME_PATTERN: str = r"^[a-z0-9_-]{1,64}$"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def bounded_content(value: str | list) -> str | list:
    """Length limits for a ``str | list`` field, which pydantic cannot constrain directly."""
    if isinstance(value, str) and len(value) > MAX_TEXT_CHARS:
        raise ValueError(f"Text content may hold at most {MAX_TEXT_CHARS} characters.")
    if isinstance(value, list) and len(value) > MAX_PARTS_PER_MESSAGE:
        raise ValueError(f"Content may hold at most {MAX_PARTS_PER_MESSAGE} parts.")
    return value


class WireTextPart(StrictModel):
    type: Literal["text"] = "text"
    text: str = Field(max_length=MAX_TEXT_CHARS)


class WireMediaPart(StrictModel):
    """Exactly one of inline base64 ``data``, a public https ``url``, or a provider ``file_id``."""

    type: Literal["image", "audio", "video", "document"]
    mime_type: str | None = Field(default=None, pattern=MIME_PATTERN, max_length=128)
    data: str | None = None
    url: str | None = Field(default=None, max_length=MAX_URL_CHARS)
    file_id: str | None = Field(default=None, max_length=MAX_ID_CHARS)
    name: str | None = Field(default=None, max_length=MAX_NAME_CHARS)

    @model_validator(mode="after")
    def _check_source(self) -> "WireMediaPart":
        if sum(source is not None for source in (self.data, self.url, self.file_id)) != 1:
            raise ValueError("A media part needs exactly one of: data, url, file_id.")
        if self.data is not None:
            try:
                base64.b64decode(self.data, validate=True)
            except (binascii.Error, ValueError) as error:
                raise ValueError("Media data must be valid base64.") from error
        try:
            if self.url is not None:
                check_public_https_url(self.url)
            if self.file_id is not None and looks_like_url(self.file_id):
                check_public_https_url(self.file_id)
        except UnsafeUrlError as error:
            raise ValueError(str(error)) from error
        return self


class WireToolCall(StrictModel):
    type: Literal["tool_call"] = "tool_call"
    id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    name: str = Field(pattern=TOOL_NAME_PATTERN)
    arguments: dict[str, Any] = Field(default_factory=dict)


ResultPart = Annotated[Union[WireTextPart, WireMediaPart], Field(discriminator="type")]


class WireToolResult(StrictModel):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    name: str | None = Field(default=None, pattern=TOOL_NAME_PATTERN)
    content: str | list[ResultPart] = ""
    is_error: bool = False

    @field_validator("content")
    @classmethod
    def _bound_content(cls, value: str | list) -> str | list:
        return bounded_content(value)


WirePart = Annotated[
    Union[WireTextPart, WireMediaPart, WireToolCall, WireToolResult],
    Field(discriminator="type"),
]


class WireMessage(StrictModel):
    """
    ``provider_content`` is the opaque replay blob a previous response returned
    in ``message.provider_content``. It is forwarded to the provider that
    produced it, so any URL inside it must pass the same public-https rule.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[WirePart] = ""
    name: str | None = Field(default=None, max_length=MAX_NAME_CHARS)
    provider: str | None = Field(default=None, pattern=PROVIDER_NAME_PATTERN)
    provider_content: Any = None

    @field_validator("content")
    @classmethod
    def _bound_content(cls, value: str | list) -> str | list:
        return bounded_content(value)

    @field_validator("provider_content")
    @classmethod
    def _check_replay_urls(cls, value: Any) -> Any:
        try:
            check_embedded_urls(value)
        except UnsafeUrlError as error:
            raise ValueError(f"provider_content: {error}") from error
        return value

    def media(self) -> Iterator[WireMediaPart]:
        """Every media part, including those inside tool results."""
        if isinstance(self.content, str):
            return
        for part in self.content:
            if isinstance(part, WireMediaPart):
                yield part
            elif isinstance(part, WireToolResult) and isinstance(part.content, list):
                yield from (item for item in part.content if isinstance(item, WireMediaPart))

    def to_core(self) -> Message:
        return Message.model_validate(self.model_dump(exclude_none=True))

