"""
Normalises whatever a caller passes as ``uploaded_file`` into content parts.

``upload_media`` returns MediaPart objects, but older call sites (and tests)
still pass the shapes providers used to return: extracted text, OpenAI-style
``image_url`` dicts, raw image bytes, or an SDK file object. All of them are
accepted here so nothing upstream has to care.
"""

from typing import Any, Iterable, Union

from core.llm_models.schemas.content import MediaPart, TextPart, kind_for_mime

ATTACHED_TEXT_TEMPLATE: str = "[Attached Content]:\n{text}"
DATA_URL_PREFIX: str = "data:"
DEFAULT_IMAGE_MIME: str = "image/png"

# Leading bytes that identify the image formats models accept.
IMAGE_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)

Attachment = Union[TextPart, MediaPart]


def sniff_image_mime(data: bytes) -> str:
    for signature, mime_type in IMAGE_SIGNATURES:
        if data.startswith(signature):
            return mime_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return DEFAULT_IMAGE_MIME


def part_from_data_url(url: str) -> MediaPart:
    """Turns a ``data:`` URL or a remote URL into a MediaPart."""
    if not url.startswith(DATA_URL_PREFIX):
        return MediaPart(type="image", url=url)

    header, _, payload = url.partition(",")
    mime_type = header[len(DATA_URL_PREFIX):].split(";")[0] or DEFAULT_IMAGE_MIME
    return MediaPart(type=kind_for_mime(mime_type), mime_type=mime_type, data=payload)


def _flatten(items: Any) -> Iterable[Any]:
    if isinstance(items, (list, tuple)):
        for item in items:
            yield from _flatten(item)
    elif items is not None:
        yield items


def _coerce_one(item: Any) -> Attachment:
    if isinstance(item, (TextPart, MediaPart)):
        return item
    if isinstance(item, str):
        return TextPart(text=ATTACHED_TEXT_TEMPLATE.format(text=item))
    if isinstance(item, (bytes, bytearray)):
        data = bytes(item)
        return MediaPart.from_bytes(data, sniff_image_mime(data))
    if isinstance(item, dict) and item.get("type") == "image_url":
        image_url = item.get("image_url")
        url = image_url.get("url", "") if isinstance(image_url, dict) else (image_url or "")
        return part_from_data_url(url)
    # An SDK object such as a Gemini File or Part: only its provider can use it.
    mime_type = getattr(item, "mime_type", None)
    return MediaPart(type=kind_for_mime(mime_type or ""), mime_type=mime_type, native=item)


def coerce_attachments(uploaded: Any) -> list[Attachment]:
    """Flattens and normalises ``uploaded_file`` (one item, a list, or nested lists)."""
    return [_coerce_one(item) for item in _flatten(uploaded)]
