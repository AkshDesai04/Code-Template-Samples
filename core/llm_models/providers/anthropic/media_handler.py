"""
Turns neutral media parts into Anthropic ``image`` and ``document`` blocks.

The Messages API reads images and PDFs natively from base64, a URL or a Files
API id, and plain text as a text document. Anything else (video, audio, office
formats) is first converted locally by ``media_adapt`` or rejected before the
request is sent.
"""

from typing import Any

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.schemas.content import MediaPart, TextPart
from core.llm_models.utils.media_adapt import PDF_MIME_TYPE, adapt_parts, is_text_like

PROVIDER_NAME: str = "anthropic"
NATIVE_MEDIA_KINDS: frozenset = frozenset({"image", "document"})
PLAIN_TEXT_MIME_TYPE: str = "text/plain"
DEFAULT_IMAGE_MIME_TYPE: str = "image/png"


def _source(part: MediaPart, default_mime: str) -> dict:
    if part.file_id is not None:
        return {"type": "file", "file_id": part.file_id}
    if part.url is not None:
        return {"type": "url", "url": part.url}
    return {"type": "base64", "media_type": part.mime_type or default_mime, "data": part.data}


def _document_block(part: MediaPart, cite: bool) -> dict:
    mime_type = (part.mime_type or "").lower()
    if part.data is not None and is_text_like(mime_type):
        text = part.to_bytes().decode("utf-8", errors="replace")
        source = {"type": "text", "media_type": PLAIN_TEXT_MIME_TYPE, "data": text}
    elif part.data is None or mime_type == PDF_MIME_TYPE:
        source = _source(part, PDF_MIME_TYPE)
    else:
        raise UnsupportedFeatureError(
            f"The '{PROVIDER_NAME}' provider cannot read {part.mime_type} documents; convert them to PDF or text.",
            provider=PROVIDER_NAME,
        )

    block: dict[str, Any] = {"type": "document", "source": source}
    if part.name:
        block["title"] = part.name
    if cite:
        block["citations"] = {"enabled": True}
    return block


def media_block(part: MediaPart, *, cite: bool = False) -> Any:
    """One content block for ``part``; an SDK object passed in is used as-is."""
    if part.native is not None:
        return part.native
    if part.type == "image":
        return {"type": "image", "source": _source(part, DEFAULT_IMAGE_MIME_TYPE)}
    return _document_block(part, cite)


def text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def content_blocks(parts: list[Any], *, cite: bool = False) -> list[Any]:
    """
    Converts text and media parts, media first: Anthropic recommends placing
    images and documents before the question about them.
    """
    adapted = adapt_parts(parts, NATIVE_MEDIA_KINDS, PROVIDER_NAME)
    media = [media_block(part, cite=cite) for part in adapted if isinstance(part, MediaPart)]
    texts = [text_block(part.text) for part in adapted if isinstance(part, TextPart) and part.text]
    return media + texts
