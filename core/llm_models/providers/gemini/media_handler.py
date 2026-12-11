"""
MediaPart <-> google.genai Part conversion, and the Files API.

Media reaches Gemini three ways: inline bytes, a URI the service fetches
(``file_data``: Files API URIs, gs:// paths, public URLs, YouTube links), or an
SDK object the caller already holds. Files API uploads exist only on the
Developer API; Vertex AI reads inline data or Cloud Storage instead.
"""

import time
from io import BytesIO
from typing import Any, Callable, Optional, TypeVar

from google.genai import types

from utils.logging import get_logger
from core.llm_models.errors import InvalidRequestError, ProviderTimeoutError
from core.llm_models.schemas import FileReference, MediaPart, kind_for_mime

logger = get_logger("GeminiMediaHandler")

PROVIDER_NAME: str = "google"
FILE_RESOURCE_PREFIX: str = "files/"
URI_MARKER: str = "://"
FILE_PROCESSING_POLL_INTERVAL: float = 2.0
FILE_PROCESSING_TIMEOUT_SECONDS: float = 600.0
DEFAULT_MIME_TYPE: str = "application/octet-stream"
T = TypeVar("T")


def file_name(file_id: str) -> str:
    """Accepts a resource name ("files/abc") or a Files API URI and returns the name."""
    if URI_MARKER in file_id:
        return FILE_RESOURCE_PREFIX + file_id.rstrip("/").rsplit("/", 1)[-1]
    return file_id if file_id.startswith(FILE_RESOURCE_PREFIX) else FILE_RESOURCE_PREFIX + file_id


def to_part(media: MediaPart, client: Any) -> types.Part:
    """Converts one MediaPart into the Part Gemini expects."""
    if media.data is not None:
        return types.Part.from_bytes(data=media.to_bytes(), mime_type=media.mime_type or DEFAULT_MIME_TYPE)
    if media.url is not None:
        return types.Part.from_uri(file_uri=media.url, mime_type=media.mime_type)
    if media.file_id is not None:
        if URI_MARKER in media.file_id:
            return types.Part.from_uri(file_uri=media.file_id, mime_type=media.mime_type)
        # A bare resource name carries no URI, so the file record supplies it.
        stored = client.files.get(name=file_name(media.file_id))
        return types.Part.from_uri(file_uri=stored.uri, mime_type=media.mime_type or stored.mime_type)
    return native_to_part(media.native)


def native_to_part(native: Any) -> types.Part:
    if isinstance(native, types.Part):
        return native
    if isinstance(native, types.File):
        return types.Part.from_uri(file_uri=native.uri, mime_type=native.mime_type)
    if isinstance(native, dict):
        return types.Part.model_validate(native)
    raise InvalidRequestError(
        f"Gemini cannot send a {type(native).__name__} as media; pass bytes, a URL, a file id, a File or a Part.",
        provider=PROVIDER_NAME,
    )


def to_tool_result_part(media: MediaPart) -> Any:
    """Media returned by a tool travels inside the function response itself."""
    if media.data is not None:
        return types.FunctionResponsePart.from_bytes(data=media.to_bytes(), mime_type=media.mime_type)
    if media.url is not None or (media.file_id and URI_MARKER in media.file_id):
        return types.FunctionResponsePart.from_uri(file_uri=media.url or media.file_id, mime_type=media.mime_type)
    raise InvalidRequestError("Gemini tool results accept inline or URI media only.", provider=PROVIDER_NAME)


def from_part(part: types.Part) -> Optional[MediaPart]:
    """Returns generated media (image or audio output) as a MediaPart."""
    if part.inline_data is not None and part.inline_data.data:
        return MediaPart.from_bytes(part.inline_data.data, part.inline_data.mime_type or DEFAULT_MIME_TYPE)
    if part.file_data is not None and part.file_data.file_uri:
        mime_type = part.file_data.mime_type or DEFAULT_MIME_TYPE
        return MediaPart(type=kind_for_mime(mime_type), mime_type=mime_type, url=part.file_data.file_uri)
    return None


def _run_once(operation: Callable[[], T]) -> T:
    return operation()


def upload(client: Any, file_bytes: bytes, mime_type: str, display_name: Optional[str] = None,
           sleep: Callable[[float], None] = time.sleep,
           retry: Callable[[Callable[[], T]], T] = _run_once) -> types.File:
    """
    Uploads through the Files API and waits until the file is usable. The
    upload itself is sent once; ``retry`` wraps only the idempotent status reads.
    """
    stored = client.files.upload(
        file=BytesIO(file_bytes),
        config=types.UploadFileConfig(mime_type=mime_type, display_name=display_name),
    )
    waited = 0.0
    while stored.state == types.FileState.PROCESSING:
        if waited >= FILE_PROCESSING_TIMEOUT_SECONDS:
            raise ProviderTimeoutError(f"File {stored.name} is still processing.", provider=PROVIDER_NAME)
        sleep(FILE_PROCESSING_POLL_INTERVAL)
        waited += FILE_PROCESSING_POLL_INTERVAL
        name = stored.name
        stored = retry(lambda: client.files.get(name=name))

    if stored.state == types.FileState.FAILED:
        raise InvalidRequestError(f"File {stored.name} failed to process.", provider=PROVIDER_NAME)
    return stored


def file_reference(stored: types.File) -> FileReference:
    return FileReference(
        id=stored.name, provider=PROVIDER_NAME, name=stored.display_name,
        mime_type=stored.mime_type, size_bytes=stored.size_bytes, uri=stored.uri,
    )


def upload_media(client: Any, vertex: bool, file_bytes: bytes, mime_type: str,
                 retry: Callable[[Callable[[], T]], T] = _run_once) -> MediaPart:
    """
    Vertex AI has no Files API under service-account auth, so media is sent
    inline there. Elsewhere it is uploaded once and referenced by URI, which
    keeps large video and audio out of every request body.
    """
    if vertex:
        logger.info(f"Inlining {mime_type} for Vertex AI.")
        return MediaPart.from_bytes(file_bytes, mime_type)
    logger.info(f"Uploading {mime_type} to the Gemini Files API.")
    stored = upload(client, file_bytes, mime_type, retry=retry)
    return MediaPart(type=kind_for_mime(mime_type), mime_type=stored.mime_type or mime_type,
                     file_id=stored.uri, name=stored.name)
