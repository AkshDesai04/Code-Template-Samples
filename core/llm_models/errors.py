"""
One error hierarchy for every provider.

Each SDK raises its own exception types. Providers translate them into these,
so callers (the router's fallback chain, the retry loop, the HTTP layer) can
react to *what went wrong* without knowing which SDK was underneath.
"""

from typing import Optional


class LLMError(Exception):
    """Base class. ``retryable`` says whether trying again could succeed."""

    retryable: bool = False
    status_code: int = 500

    def __init__(
        self,
        message: str,
        *,
        provider: Optional[str] = None,
        status_code: Optional[int] = None,
        retry_after: Optional[float] = None,
    ):
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.retry_after = retry_after
        if status_code is not None:
            self.status_code = status_code


class InvalidRequestError(LLMError):
    status_code = 400


class AuthenticationError(LLMError):
    status_code = 401


class PermissionDeniedError(LLMError):
    status_code = 403


class ModelNotFoundError(LLMError):
    status_code = 404


class RequestTooLargeError(LLMError):
    status_code = 413


class ContentFilterError(LLMError):
    """The provider's safety system blocked the request or the response."""

    status_code = 422


class RateLimitError(LLMError):
    retryable = True
    status_code = 429


class ProviderTimeoutError(LLMError):
    retryable = True
    status_code = 504


class ProviderUnavailableError(LLMError):
    """The provider failed or is overloaded (5xx, connection errors)."""

    retryable = True
    status_code = 502


class EmptyResponseError(LLMError):
    """The provider answered successfully but with nothing usable."""

    retryable = True
    status_code = 502


class StructuredOutputError(LLMError):
    """The model's output did not match the requested schema."""

    retryable = True
    status_code = 502


class UnsupportedFeatureError(LLMError, NotImplementedError):
    """The provider (or this model) has no such capability."""

    status_code = 501


class AllModelsFailedError(LLMError, RuntimeError):
    """Every model in a fallback chain failed; ``__cause__`` is the last error."""

    status_code = 502


STATUS_TO_ERROR: dict[int, type[LLMError]] = {
    400: InvalidRequestError,
    401: AuthenticationError,
    403: PermissionDeniedError,
    404: ModelNotFoundError,
    408: ProviderTimeoutError,
    409: ProviderUnavailableError,
    413: RequestTooLargeError,
    422: InvalidRequestError,
    429: RateLimitError,
    504: ProviderTimeoutError,
}


def error_from_status(
    status_code: Optional[int],
    message: str,
    *,
    provider: str,
    retry_after: Optional[float] = None,
) -> LLMError:
    """Builds the right LLMError for an HTTP status returned by a provider."""
    if status_code is None:
        error_type: type[LLMError] = ProviderUnavailableError
    elif status_code in STATUS_TO_ERROR:
        error_type = STATUS_TO_ERROR[status_code]
    elif status_code >= 500:
        error_type = ProviderUnavailableError
    else:
        error_type = InvalidRequestError

    return error_type(message, provider=provider, retry_after=retry_after)
