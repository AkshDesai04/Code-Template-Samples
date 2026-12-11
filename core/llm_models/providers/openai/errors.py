"""
OpenAI failures -> the shared LLMError hierarchy.
"""

from typing import Any, Optional

from pydantic import ValidationError

from core.llm_models.errors import (
    AuthenticationError,
    ContentFilterError,
    InvalidRequestError,
    LLMError,
    PermissionDeniedError,
    ProviderUnavailableError,
    RateLimitError,
    StructuredOutputError,
)
from core.llm_models.providers.openai.client import PROVIDER_NAME
from core.llm_models.providers.openai_compat import translate_openai_error

# How the API words "this model cannot be used through /chat/completions".
# It sends no dedicated error code for it, so the message is all there is.
NOT_A_CHAT_MODEL_PATTERNS: tuple[str, ...] = (
    "not a chat model",
    "not supported in the v1/chat/completions endpoint",
    "only supported in v1/responses",
)
NOT_A_CHAT_MODEL_STATUSES: frozenset = frozenset({400, 404})

# Responses API error codes (ResponseError.code) that are the caller's fault
# or a rate limit; any other failure is treated as a transient server error.
INVALID_INPUT_CODES: tuple[str, ...] = (
    "invalid_prompt", "invalid_image", "invalid_image_format", "invalid_base64_image", "invalid_image_url",
    "image_too_large", "image_too_small", "image_parse_error", "invalid_image_mode", "image_file_too_large",
    "unsupported_image_media_type", "empty_image_file", "failed_to_download_image", "image_file_not_found",
)
RESPONSE_ERROR_TYPES: dict[str, type[LLMError]] = {
    **{code: InvalidRequestError for code in INVALID_INPUT_CODES},
    "rate_limit_exceeded": RateLimitError,
    "image_content_policy_violation": ContentFilterError,
    "bio_policy": ContentFilterError,
}

# Account conditions the API reports with a misleading status: an exhausted
# quota or inactive billing arrives as 429, but waiting will not fix it, so it
# must not be retried as a rate limit.
ACCOUNT_ERROR_CODES: dict[str, type[LLMError]] = {
    "invalid_api_key": AuthenticationError,
    "insufficient_quota": PermissionDeniedError,
    "billing_not_active": PermissionDeniedError,
    "billing_hard_limit_reached": PermissionDeniedError,
}


def translate_error(error: Exception) -> LLMError:
    import openai

    if isinstance(error, LLMError):
        return error
    # Raised by the SDK's parse helper after a successful call.
    if isinstance(error, openai.ContentFilterFinishReasonError):
        return ContentFilterError(str(error), provider=PROVIDER_NAME)
    if isinstance(error, (openai.LengthFinishReasonError, ValidationError)):
        return StructuredOutputError(f"Structured output could not be parsed: {type(error).__name__}.", provider=PROVIDER_NAME)
    if isinstance(error, openai.APIStatusError):
        code = getattr(error, "code", None) or getattr(error, "type", None)
        if code in ACCOUNT_ERROR_CODES:
            message = getattr(error, "message", None) or str(error)
            return ACCOUNT_ERROR_CODES[code](message, provider=PROVIDER_NAME)
    return translate_openai_error(error, PROVIDER_NAME)


def is_not_chat_model_error(error: Exception) -> bool:
    """True when Chat Completions refused the model because it is Responses-only."""
    import openai

    if not isinstance(error, openai.APIStatusError) or error.status_code not in NOT_A_CHAT_MODEL_STATUSES:
        return False
    message = (getattr(error, "message", None) or str(error)).lower()
    return any(pattern in message for pattern in NOT_A_CHAT_MODEL_PATTERNS)


def response_failure(code: Optional[str], message: Optional[str]) -> LLMError:
    """Builds the error for a Responses API turn that failed server-side."""
    error_type = RESPONSE_ERROR_TYPES.get(code or "", ProviderUnavailableError)
    return error_type(message or f"The response failed ({code or 'unknown error'}).", provider=PROVIDER_NAME)


def failure_of(response: Any) -> Optional[LLMError]:
    """The error carried by a failed Response object, if it failed."""
    if getattr(response, "status", None) != "failed":
        return None
    error = getattr(response, "error", None)
    return response_failure(getattr(error, "code", None), getattr(error, "message", None))
