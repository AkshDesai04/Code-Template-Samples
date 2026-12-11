"""
Validation of multipart file uploads: count, declared MIME type and size.

The size is enforced while reading (one byte past the limit is enough to
reject), so an oversized part is never held in memory whole. The whole request
is already capped by the body-size middleware; this is the per-file limit.
"""

from fastapi import UploadFile

from api.config import Settings
from api.errors import ApiError
from core.llm_models.schemas import MediaPart

MAX_FILENAME_CHARS: int = 255
DEFAULT_FILENAME: str = "upload"


def _mime_type(upload: UploadFile) -> str:
    return (upload.content_type or "").split(";")[0].strip().lower()


def _safe_name(upload: UploadFile) -> str:
    """The client's filename is only metadata; strip any path and control characters."""
    raw = (upload.filename or DEFAULT_FILENAME).replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = "".join(character for character in raw if character.isprintable())
    return cleaned[:MAX_FILENAME_CHARS] or DEFAULT_FILENAME


def read_upload(upload: UploadFile, settings: Settings) -> tuple[bytes, str, str]:
    """Returns (bytes, mime type, sanitised name) or raises a client error."""
    mime_type = _mime_type(upload)
    allowed = {item.lower() for item in settings.allowed_upload_mime_types}
    if mime_type not in allowed:
        raise ApiError(415, "unsupported_media_type", f"Files of type '{mime_type or 'unknown'}' are not accepted.")
    data = upload.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise ApiError(413, "request_too_large", f"Each file may be at most {settings.max_upload_bytes} bytes.")
    if not data:
        raise ApiError(400, "invalid_request", "Uploaded files may not be empty.")
    return data, mime_type, _safe_name(upload)


def read_uploads_as_media(uploads: list[UploadFile], settings: Settings) -> list[MediaPart]:
    if len(uploads) > settings.max_upload_files:
        raise ApiError(400, "limit_exceeded", f"At most {settings.max_upload_files} files may be uploaded at once.")
    media = []
    for upload in uploads:
        data, mime_type, name = read_upload(upload, settings)
        media.append(MediaPart.from_bytes(data, mime_type, name=name))
    return media
