"""
``POST /v1/files`` and ``DELETE /v1/files/{provider}/{file_id}``: provider Files APIs.

Files are stored with the provider under the server's own credentials and
this layer keeps no record of which API key uploaded what, so any authorised
caller can reference or delete any file id it knows. Multi-tenant deployments
must add ownership tracking before exposing these routes.
"""

from typing import Any

from fastapi import APIRouter, Depends, File, Form, Path, UploadFile
from fastapi.responses import Response

from api.config import Settings, settings_dependency
from api.dependencies import authorize
from api.errors import ApiError
from api.services.llm import LLMGateway, get_llm
from api.services.module_factory import ApiChatModule
from api.services.policy import check_provider_allowed
from api.services.serialization import to_jsonable
from api.services.uploads import read_upload

MAX_PROVIDER_FIELD_CHARS: int = 32
# Provider ids look like "file-abc123" or "files/abc123"; nothing else is forwarded.
FILE_ID_PATTERN: str = r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,255}$"
FORBIDDEN_SEGMENTS: frozenset[str] = frozenset({"", ".", ".."})

router = APIRouter(prefix="/v1", tags=["files"], dependencies=[Depends(authorize)])


def _provider(provider: str, settings: Settings, llm: LLMGateway) -> Any:
    provider_key = check_provider_allowed(provider, settings)
    return llm.provider(provider_key, ApiChatModule(models=[], timeout=settings.llm_timeout_seconds))


@router.post("/files", status_code=201)
def upload_file(file: UploadFile = File(),
                provider: str = Form(min_length=1, max_length=MAX_PROVIDER_FIELD_CHARS),
                settings: Settings = Depends(settings_dependency),
                llm: LLMGateway = Depends(get_llm)) -> dict[str, Any]:
    instance = _provider(provider, settings, llm)
    data, mime_type, name = read_upload(file, settings)
    return to_jsonable(instance.upload_file(data, mime_type, name=name))


@router.delete("/files/{provider}/{file_id:path}", status_code=204)
def delete_file(provider: str = Path(max_length=MAX_PROVIDER_FIELD_CHARS),
                file_id: str = Path(pattern=FILE_ID_PATTERN),
                settings: Settings = Depends(settings_dependency),
                llm: LLMGateway = Depends(get_llm)) -> Response:
    # SDKs put the id into a URL path; a ".." segment could aim the server's
    # credentials at a different provider endpoint.
    if any(segment in FORBIDDEN_SEGMENTS for segment in file_id.split("/")):
        raise ApiError(400, "invalid_request", "Invalid file id.")
    _provider(provider, settings, llm).delete_file(file_id)
    return Response(status_code=204)
