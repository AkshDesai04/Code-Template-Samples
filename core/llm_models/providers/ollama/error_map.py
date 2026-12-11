"""
Maps Ollama SDK and transport exceptions onto the shared LLMError hierarchy.
"""

import httpx

from core.llm_models.errors import (
    InvalidRequestError, LLMError, ProviderTimeoutError, ProviderUnavailableError, error_from_status,
)
from core.llm_models.providers.ollama.config import (
    AUTO_PULL_SECRET, PROVIDER_NAME, display_host, is_auto_pull_enabled, load_sdk,
)

UNREACHABLE_TEMPLATE: str = "Could not reach the Ollama server at {host}. Check that it is running and reachable."
TIMEOUT_TEMPLATE: str = "The Ollama server at {host} timed out."
NOT_FOUND_HINT: str = " Run `ollama pull <model>` on the server or set {secret}=1 to pull models on demand."
UNKNOWN_STATUS: int = 0


def is_model_missing(error: Exception) -> bool:
    return isinstance(error, load_sdk().ResponseError) and error.status_code == 404


def translate_error(error: Exception, host: str) -> LLMError:
    sdk = load_sdk()
    label = display_host(host)

    if isinstance(error, sdk.ResponseError):
        message = str(error.error)
        if error.status_code == 404 and not is_auto_pull_enabled():
            message += NOT_FOUND_HINT.format(secret=AUTO_PULL_SECRET)
        status = error.status_code if error.status_code > UNKNOWN_STATUS else None
        return error_from_status(status, message, provider=PROVIDER_NAME)
    if isinstance(error, sdk.RequestError):
        return InvalidRequestError(str(error), provider=PROVIDER_NAME)
    if isinstance(error, httpx.TimeoutException):
        return ProviderTimeoutError(TIMEOUT_TEMPLATE.format(host=label), provider=PROVIDER_NAME)
    if isinstance(error, (ConnectionError, httpx.TransportError)):
        return ProviderUnavailableError(UNREACHABLE_TEMPLATE.format(host=label), provider=PROVIDER_NAME)
    return LLMError(f"{type(error).__name__}: {error}", provider=PROVIDER_NAME)
