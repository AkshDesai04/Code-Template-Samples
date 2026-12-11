"""
Graceful degradation for media a provider cannot take natively.

A provider declares which media kinds its API accepts. Anything else is
converted locally to something it does accept (a PDF becomes extracted text, a
video becomes sampled frames) or rejected with a clear error, rather than being
sent and failing remotely.
"""

from typing import Any, Iterable, List

from core.llm_models.attachments import ATTACHED_TEXT_TEMPLATE, part_from_data_url
from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.schemas.content import MediaPart, TextPart
from core.llm_models.utils.media_utils import extract_text_from_pdf_bytes, process_video_frames

PDF_MIME_TYPE: str = "application/pdf"
TEXT_LIKE_MIME_TYPES: frozenset = frozenset({
    "application/json", "application/xml", "application/x-yaml", "application/yaml",
    "application/javascript", "application/sql", "application/csv",
})


def is_text_like(mime_type: str | None) -> bool:
    mime = (mime_type or "").lower()
    return mime.startswith("text/") or mime in TEXT_LIKE_MIME_TYPES


def _as_text(part: MediaPart) -> TextPart:
    if part.mime_type == PDF_MIME_TYPE:
        text = extract_text_from_pdf_bytes(part.to_bytes())
    else:
        text = part.to_bytes().decode("utf-8", errors="replace")
    return TextPart(text=ATTACHED_TEXT_TEMPLATE.format(text=text))


def _as_frames(part: MediaPart) -> List[MediaPart]:
    return [part_from_data_url(frame["image_url"]["url"]) for frame in process_video_frames(part.to_bytes())]


def adapt_part(part: Any, supported: frozenset, provider: str) -> List[Any]:
    """Returns ``part`` unchanged when supported, else its local conversion."""
    if not isinstance(part, MediaPart) or part.type in supported:
        return [part]

    if part.data is not None:
        if part.type == "document" and (part.mime_type == PDF_MIME_TYPE or is_text_like(part.mime_type)):
            return [_as_text(part)]
        if part.type == "video" and "image" in supported:
            return _as_frames(part)

    raise UnsupportedFeatureError(
        f"The '{provider}' provider cannot accept {part.type} input"
        f"{f' ({part.mime_type})' if part.mime_type else ''} in this form.",
        provider=provider,
    )


def adapt_parts(parts: Iterable[Any], supported: frozenset, provider: str) -> List[Any]:
    """Adapts every part of a message for a provider's supported media kinds."""
    adapted: List[Any] = []
    for part in parts:
        adapted.extend(adapt_part(part, supported, provider))
    return adapted
