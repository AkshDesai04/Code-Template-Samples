"""
google-genai exceptions -> the shared LLMError hierarchy.

APIError carries the HTTP status as a typed ``code``, so classification never
inspects message text. Transport failures surface as httpx exceptions and
credential failures as google-auth exceptions. The SDK raises ValueError for
requests it refuses to send (an option the backend lacks) and pydantic's
ValidationError for a malformed config; the latter is reported by field name
only, since its default message echoes the offending values (possibly prompt
text) back.

Google reports some account problems with a client-fault status (an invalid
API key is 400 INVALID_ARGUMENT), and an InvalidRequestError's message is
returned to API callers. Those are reclassified from the typed ErrorInfo
``reason`` and the RPC ``status``; a short list of message phrases is the
fallback for responses that carry neither.
"""

from typing import Any, Optional, Type

import httpx
from google.auth import exceptions as auth_errors
from google.genai import errors as genai_errors
from pydantic import ValidationError

from core.llm_models.errors import (
    AuthenticationError,
    InvalidRequestError,
    LLMError,
    PermissionDeniedError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    error_from_status,
)

PROVIDER_NAME: str = "google"
RETRY_AFTER_HEADER: str = "retry-after"
SERVER_ERROR_STATUS: int = 500

# google.rpc.ErrorInfo reasons and RPC statuses that are not the caller's request at fault.
REASON_ERRORS: dict[str, Type[LLMError]] = {
    **dict.fromkeys(("API_KEY_INVALID", "API_KEY_EXPIRED", "ACCESS_TOKEN_EXPIRED", "CREDENTIALS_MISSING",
                     "ACCESS_TOKEN_TYPE_UNSUPPORTED", "UNAUTHENTICATED"), AuthenticationError),
    **dict.fromkeys(("API_KEY_SERVICE_BLOCKED", "API_KEY_HTTP_REFERRER_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED",
                     "API_KEY_ANDROID_APP_BLOCKED", "API_KEY_IOS_APP_BLOCKED", "BILLING_DISABLED",
                     "SERVICE_DISABLED", "USER_PROJECT_DENIED", "CONSUMER_INVALID", "CONSUMER_SUSPENDED",
                     "ACCESS_TOKEN_SCOPE_INSUFFICIENT", "IAM_PERMISSION_DENIED", "PERMISSION_DENIED"),
                    PermissionDeniedError),
    **dict.fromkeys(("RATE_LIMIT_EXCEEDED", "RESOURCE_EXHAUSTED"), RateLimitError),
}
# Fallback only, for errors without a typed reason. Lower-case substrings.
MESSAGE_ERRORS: tuple[tuple[str, Type[LLMError]], ...] = (
    ("api key not valid", AuthenticationError),
    ("api key expired", AuthenticationError),
    ("billing", PermissionDeniedError),
    ("quota project", PermissionDeniedError),
)


def _retry_after(response: Any) -> Optional[float]:
    headers = getattr(response, "headers", None)
    value = headers.get(RETRY_AFTER_HEADER) if headers is not None else None
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        # An HTTP-date Retry-After is rare here; the backoff policy covers it.
        return None


def _reasons(error: genai_errors.APIError) -> list[str]:
    """The ErrorInfo reasons in the body, then the RPC status."""
    body = error.details if isinstance(error.details, dict) else {}
    details = (body.get("error") or {}).get("details") if isinstance(body.get("error"), dict) else None
    reasons = [str(item.get("reason")) for item in details or [] if isinstance(item, dict) and item.get("reason")]
    return reasons + ([str(error.status)] if error.status else [])


def _account_error(error: genai_errors.APIError) -> Optional[Type[LLMError]]:
    """The error type for a credential, permission, billing or quota condition, if this is one."""
    for reason in _reasons(error):
        if reason.upper() in REASON_ERRORS:
            return REASON_ERRORS[reason.upper()]
    message = (error.message or "").lower()
    return next((error_type for phrase, error_type in MESSAGE_ERRORS if phrase in message), None)


def translate_error(error: Exception) -> LLMError:
    if isinstance(error, LLMError):
        return error
    if isinstance(error, genai_errors.APIError):
        message = f"Gemini API error {error.code} {error.status or ''}: {error.message or ''}".strip()
        # Server faults stay retryable whatever their body says.
        account_error = _account_error(error) if (error.code or 0) < SERVER_ERROR_STATUS else None
        if account_error is not None:
            return account_error(message, provider=PROVIDER_NAME, retry_after=_retry_after(error.response))
        return error_from_status(error.code, message, provider=PROVIDER_NAME, retry_after=_retry_after(error.response))
    if isinstance(error, httpx.TimeoutException):
        return ProviderTimeoutError("Gemini request timed out.", provider=PROVIDER_NAME)
    if isinstance(error, httpx.TransportError):
        return ProviderUnavailableError(f"Could not reach Gemini: {type(error).__name__}.", provider=PROVIDER_NAME)
    if isinstance(error, (auth_errors.RefreshError, auth_errors.DefaultCredentialsError)):
        return AuthenticationError(f"Google credentials were rejected: {type(error).__name__}.", provider=PROVIDER_NAME)
    if isinstance(error, ValidationError):
        fields = ", ".join(".".join(map(str, item["loc"])) for item in error.errors(include_input=False))
        return InvalidRequestError(f"Invalid Gemini request field(s): {fields}.", provider=PROVIDER_NAME)
    if isinstance(error, (ValueError, TypeError)):
        return InvalidRequestError(f"Gemini rejected the request before sending it: {error}", provider=PROVIDER_NAME)
    return LLMError(f"Unexpected Gemini error: {type(error).__name__}: {error}", provider=PROVIDER_NAME)
