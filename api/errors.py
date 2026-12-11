"""
One JSON error envelope for every failure: ``{"error": {type, message, provider?, request_id}}``.

Provider errors are re-classified here so a client can never learn how the
server's own provider credentials failed, and unexpected exceptions only ever
surface as a generic message; the detail stays in the server log next to the
request id.
"""

import math
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from core.llm_models.errors import (
    AllModelsFailedError, AuthenticationError, ContentFilterError, InvalidRequestError, LLMError,
    ModelNotFoundError, PermissionDeniedError, ProviderTimeoutError, RateLimitError,
    RequestTooLargeError, UnsupportedFeatureError,
)
from utils.logging import get_logger

logger = get_logger("API.Errors")

GENERIC_INTERNAL_MESSAGE: str = "An internal error occurred."
GENERIC_UPSTREAM_MESSAGE: str = "The model provider could not complete the request."
UPSTREAM_TIMEOUT_MESSAGE: str = "The model provider did not respond in time."
UPSTREAM_RATE_LIMIT_MESSAGE: str = "The model provider is rate limiting requests; retry later."
VALIDATION_MESSAGE: str = "The request is invalid."
UNWRAP_DEPTH_LIMIT: int = 8
# A "client fault" message that mentions any of these (case-insensitive) is
# about the server's own provider account, not the caller's request: it is
# replaced by GENERIC_UPSTREAM_MESSAGE. The adapters classify such errors as
# auth/permission failures already; this is the second line of defence.
SENSITIVE_MESSAGE_MARKERS: tuple[str, ...] = (
    "api key", "api_key", "credential", "billing", "quota", "permission", "service account", "organization",
)

# Errors caused by what the client sent: their message is safe and useful to return.
CLIENT_FAULT_TYPES: dict[type[LLMError], str] = {
    InvalidRequestError: "invalid_request",
    UnsupportedFeatureError: "unsupported_feature",
    ContentFilterError: "content_filter",
    ModelNotFoundError: "model_not_found",
    RequestTooLargeError: "request_too_large",
}
HTTP_STATUS_TYPES: dict[int, str] = {
    401: "authentication_error", 403: "permission_denied", 404: "not_found",
    405: "method_not_allowed", 413: "request_too_large", 429: "rate_limited",
}


class ApiError(Exception):
    """An error raised by the HTTP layer itself, with a client-safe message."""

    def __init__(self, status_code: int, error_type: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.message = message
        self.headers = headers or {}


@dataclass(frozen=True)
class ClassifiedError:
    status_code: int
    error_type: str
    message: str
    provider: str | None = None
    retry_after: float | None = None


def request_id_of(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def error_body(error_type: str, message: str, request_id: str | None, **extra: Any) -> dict[str, Any]:
    payload = {"type": error_type, "message": message, "request_id": request_id}
    payload.update({key: value for key, value in extra.items() if value is not None})
    return {"error": payload}


def unwrap_llm_error(error: LLMError) -> LLMError:
    """A fallback chain wraps the real failure; classify the last model's error instead."""
    for _ in range(UNWRAP_DEPTH_LIMIT):
        if not isinstance(error, AllModelsFailedError) or not isinstance(error.__cause__, LLMError):
            break
        error = error.__cause__
    return error


def client_safe_message(message: str | None) -> str:
    """The provider's message, unless it reveals credential, billing or account state."""
    lowered = (message or "").lower()
    if not lowered or any(marker in lowered for marker in SENSITIVE_MESSAGE_MARKERS):
        return GENERIC_UPSTREAM_MESSAGE
    return message


def classify_llm_error(error: LLMError) -> ClassifiedError:
    error = unwrap_llm_error(error)
    for error_class, error_type in CLIENT_FAULT_TYPES.items():
        if isinstance(error, error_class):
            return ClassifiedError(error.status_code, error_type, client_safe_message(error.message), error.provider)
    if isinstance(error, RateLimitError):
        return ClassifiedError(429, "rate_limited", UPSTREAM_RATE_LIMIT_MESSAGE, error.provider, error.retry_after)
    if isinstance(error, ProviderTimeoutError):
        return ClassifiedError(504, "upstream_timeout", UPSTREAM_TIMEOUT_MESSAGE, error.provider)
    # Authentication / permission failures are the server's credentials, not
    # the caller's: they fall through to the same opaque 502 as any outage.
    if isinstance(error, (AuthenticationError, PermissionDeniedError)):
        logger.error(f"Provider '{error.provider}' rejected the server's credentials ({type(error).__name__}).")
    return ClassifiedError(502, "upstream_error", GENERIC_UPSTREAM_MESSAGE, error.provider)


def classify_exception(error: BaseException) -> ClassifiedError:
    """Classifies anything that can escape an endpoint or a stream."""
    if isinstance(error, ApiError):
        return ClassifiedError(error.status_code, error.error_type, error.message)
    if isinstance(error, LLMError):
        return classify_llm_error(error)
    return ClassifiedError(500, "internal_error", GENERIC_INTERNAL_MESSAGE)


def classified_response(classified: ClassifiedError, request_id: str | None,
                        headers: dict[str, str] | None = None) -> JSONResponse:
    response_headers = dict(headers or {})
    if classified.retry_after is not None:
        response_headers["Retry-After"] = str(max(1, math.ceil(classified.retry_after)))
    body = error_body(classified.error_type, classified.message, request_id, provider=classified.provider)
    return JSONResponse(body, status_code=classified.status_code, headers=response_headers)


def log_failure(error: BaseException, request_id: str | None) -> None:
    """LLM errors are expected operational events; anything else gets a traceback."""
    if isinstance(error, LLMError):
        root = unwrap_llm_error(error)
        logger.warning(
            f"[{request_id}] {type(root).__name__} from provider '{root.provider}' "
            f"(status {root.status_code}): {root.message}"
        )
    elif not isinstance(error, ApiError):
        # A tuple, because the Lambda logger does not accept an exception instance.
        exc_info = (type(error), error, error.__traceback__)
        logger.error(f"[{request_id}] Unhandled {type(error).__name__}.", exc_info=exc_info)


async def _api_error_handler(request: Request, error: ApiError) -> JSONResponse:
    return classified_response(classify_exception(error), request_id_of(request), error.headers)


async def _llm_error_handler(request: Request, error: LLMError) -> JSONResponse:
    log_failure(error, request_id_of(request))
    return classified_response(classify_llm_error(error), request_id_of(request))


async def _validation_handler(request: Request, error: RequestValidationError) -> JSONResponse:
    # Only location, message and type: never the offending input or its context.
    details = [
        {"loc": [str(part) for part in item.get("loc", ())], "msg": item.get("msg", ""), "type": item.get("type", "")}
        for item in error.errors()
    ]
    body = error_body("validation_error", VALIDATION_MESSAGE, request_id_of(request), details=details)
    return JSONResponse(body, status_code=422)


async def _http_error_handler(request: Request, error: StarletteHTTPException) -> JSONResponse:
    error_type = HTTP_STATUS_TYPES.get(error.status_code, "http_error")
    message = error.detail if isinstance(error.detail, str) else VALIDATION_MESSAGE
    body = error_body(error_type, message, request_id_of(request))
    return JSONResponse(body, status_code=error.status_code, headers=getattr(error, "headers", None))


def register_exception_handlers(app: FastAPI) -> None:
    """Unexpected exceptions are handled by the request-context middleware instead (see there for why)."""
    app.add_exception_handler(ApiError, _api_error_handler)
    app.add_exception_handler(LLMError, _llm_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_handler)
    app.add_exception_handler(StarletteHTTPException, _http_error_handler)
