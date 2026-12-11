"""
Turns a message's content parts into the text and image bytes Ollama accepts.
"""

from typing import Any, Iterable

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.providers.ollama.config import PROVIDER_NAME
from core.llm_models.schemas.content import MediaPart, TextPart
from core.llm_models.utils.media_adapt import adapt_parts

NATIVE_MEDIA_KINDS: frozenset = frozenset({"image"})
TEXT_SEPARATOR: str = "\n\n"
REMOTE_MEDIA_MESSAGE: str = (
    "The 'ollama' provider only accepts inline media. Remote URLs and provider file ids are "
    "rejected because this server must never fetch arbitrary URLs itself."
)


def image_bytes(part: MediaPart) -> bytes:
    """Decodes an inline image; anything that would need a fetch is refused (SSRF)."""
    if part.data is None:
        raise UnsupportedFeatureError(REMOTE_MEDIA_MESSAGE, provider=PROVIDER_NAME)
    return part.to_bytes()


def split_parts(parts: Iterable[Any]) -> tuple[str, list[bytes]]:
    """
    Returns (text, images) for one message. PDFs become text and videos become
    frames first, because Ollama only takes images natively.
    """
    texts: list[str] = []
    images: list[bytes] = []
    for part in adapt_parts(parts, NATIVE_MEDIA_KINDS, PROVIDER_NAME):
        if isinstance(part, TextPart):
            texts.append(part.text)
        elif isinstance(part, MediaPart):
            images.append(image_bytes(part))
    return TEXT_SEPARATOR.join(texts), images
