"""
``POST /v1/chat`` (JSON) and ``POST /v1/chat/upload`` (multipart with files).

The JSON endpoint is a plain ``def``: the provider SDK calls block, so FastAPI
runs it in its thread pool. Tools are never executed here; a response with
``tool_calls`` goes back to the client, which sends the results in a follow-up.

The upload endpoint parses the form itself instead of declaring ``Form()`` /
``File()`` parameters, because FastAPI calls ``Request.form()`` with
Starlette's defaults: non-file fields capped at 1 MiB (too small for a long
chat JSON) and up to 1000 parts. Here the field limit follows
MAX_REQUEST_BYTES and the part count follows MAX_UPLOAD_FILES.
"""

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import FormData, UploadFile

from api.config import Settings, settings_dependency
from api.dependencies import authorize
from api.errors import request_id_of
from api.schemas.chat import ChatRequest
from api.services.llm import LLMGateway, get_llm
from api.services.module_factory import build_chat_module
from api.services.serialization import to_jsonable
from api.services.sse import sse_response
from api.services.uploads import read_uploads_as_media
from core.llm_models.schemas import MediaPart

REQUEST_FIELD: str = "request"
FILES_FIELD: str = "files"
# The only non-file field is ``request``; a little slack keeps the error a clear 422.
MAX_FORM_FIELDS: int = 4
UPLOAD_OPENAPI: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {"multipart/form-data": {"schema": {
            "type": "object",
            "required": [REQUEST_FIELD, FILES_FIELD],
            "properties": {
                REQUEST_FIELD: {"type": "string", "description": "The chat request as JSON."},
                FILES_FIELD: {"type": "array", "items": {"type": "string", "format": "binary"}},
            },
        }}},
    },
}

router = APIRouter(prefix="/v1", tags=["chat"], dependencies=[Depends(authorize)])


def _run_chat(body: ChatRequest, request: Request, settings: Settings, llm: LLMGateway,
              attachments: list[MediaPart] | None = None) -> Any:
    module = build_chat_module(body, settings, attachments)
    if body.stream:
        # Opening the stream happens here, so failures before the first event
        # still get a proper HTTP status rather than an in-stream error event.
        return sse_response(llm.stream(module), request_id_of(request))
    return JSONResponse(to_jsonable(llm.generate(module)))


@router.post("/chat")
def chat(body: ChatRequest, request: Request, settings: Settings = Depends(settings_dependency),
         llm: LLMGateway = Depends(get_llm)) -> Any:
    return _run_chat(body, request, settings, llm)


def _missing(field: str) -> RequestValidationError:
    return RequestValidationError([{"loc": ("body", field), "msg": "Field required", "type": "missing"}])


def _parse_upload_form(form: FormData) -> tuple[ChatRequest, list[UploadFile]]:
    request_json = form.get(REQUEST_FIELD)
    if not isinstance(request_json, str):
        raise _missing(REQUEST_FIELD)
    files = [item for item in form.getlist(FILES_FIELD) if isinstance(item, UploadFile)]
    if not files:
        raise _missing(FILES_FIELD)
    try:
        body = ChatRequest.model_validate_json(request_json)
    except ValidationError as error:
        # Re-raised as a request error so the 422 handler strips the input values.
        raise RequestValidationError(
            [{**item, "loc": ("body", REQUEST_FIELD, *item["loc"])} for item in error.errors()]
        ) from None
    return body, files


@router.post("/chat/upload", openapi_extra=UPLOAD_OPENAPI)
async def chat_upload(request: Request, settings: Settings = Depends(settings_dependency),
                      llm: LLMGateway = Depends(get_llm)) -> Any:
    # One file part over MAX_UPLOAD_FILES makes Starlette answer 400 while parsing.
    limits = {"max_files": settings.max_upload_files, "max_fields": MAX_FORM_FIELDS,
              "max_part_size": settings.max_request_bytes}
    async with request.form(**limits) as form:
        body, files = _parse_upload_form(form)
        attachments = await run_in_threadpool(read_uploads_as_media, files, settings)
    # The provider call blocks, so it runs in the thread pool like the JSON endpoint.
    return await run_in_threadpool(_run_chat, body, request, settings, llm, attachments)
