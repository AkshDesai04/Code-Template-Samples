"""
Maps ``anthropic`` SDK exceptions onto the shared LLMError hierarchy.

Transport failures are told apart by the SDK's typed classes; HTTP failures by
status code through ``error_from_status``. An error raised mid-stream arrives
as a plain ``APIStatusError`` with status 200 (or none), so there the API error
``type`` decides instead. Messages are the API's own and never contain the
prompt.

A 402 ``billing_error`` is an account condition, not a malformed request, so
it becomes PermissionDeniedError rather than the generic 4xx fallback.
"""

from typing import Any, Optional

from core.llm_models.errors import (
    InvalidRequestError,
    LLMError,
    PermissionDeniedError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    error_from_status,
)
from core.llm_models.providers.anthropic.media_handler import PROVIDER_NAME

RETRY_AFTER_HEADER: str = "retry-after"
SUCCESS_STATUS: int = 200
BILLING_STATUS: int = 402

# API error types, for errors that carry no meaningful HTTP status.
ERROR_TYPE_STATUS: dict[str, int] = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "conflict_error": 409,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}


def _retry_after(error: Any) -> Optional[float]:
    """Seconds from a numeric Retry-After header; an HTTP date is ignored."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    value = headers.get(RETRY_AFTER_HEADER) if headers is not None else None
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _status(error: Any) -> Optional[int]:
    status = getattr(error, "status_code", None)
    if status is None or status == SUCCESS_STATUS:
        return ERROR_TYPE_STATUS.get(getattr(error, "type", None) or "")
    return status


def translate_error(error: Exception) -> LLMError:
    import anthropic

    message = str(getattr(error, "message", None) or error)

    # APITimeoutError subclasses APIConnectionError, so it is checked first.
    if isinstance(error, anthropic.APITimeoutError):
        return ProviderTimeoutError(message, provider=PROVIDER_NAME)
    if isinstance(error, anthropic.APIConnectionError):
        return ProviderUnavailableError(message, provider=PROVIDER_NAME)
    if isinstance(error, anthropic.APIStatusError):
        status = _status(error)
        if status == BILLING_STATUS:
            return PermissionDeniedError(message, provider=PROVIDER_NAME)
        return error_from_status(status, message, provider=PROVIDER_NAME, retry_after=_retry_after(error))
    # Raised by the SDK before sending (bad arguments, the long-request guard).
    if isinstance(error, (TypeError, ValueError)):
        return InvalidRequestError(message, provider=PROVIDER_NAME)
    return LLMError(message, provider=PROVIDER_NAME)
