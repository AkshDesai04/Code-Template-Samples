"""
Client construction, error translation and embeddings for any server that
speaks the OpenAI protocol.
"""

import time
from typing import Any, List, Optional, Union

from core.llm_models.client_cache import fingerprint, get_client
from core.llm_models.errors import (
    ContentFilterError,
    LLMError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    error_from_status,
)
from core.llm_models.schemas import Usage
from core.llm_models.timeouts import client_timeout_seconds
from core.llm_models.usage import record_usage

EMBEDDING_MODULE_NAME: str = "Embedding"
CONTENT_FILTER_CODES: frozenset = frozenset({"content_filter", "content_policy_violation"})
RETRY_AFTER_HEADER: str = "retry-after"


def build_client(provider: str, api_key: Optional[str], base_url: Optional[str] = None) -> Any:
    """
    Returns the shared OpenAI SDK client for this key and endpoint. The SDK's
    own retries are disabled: core.llm_models.retry is the only retry layer.
    """
    def create() -> Any:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise ImportError(f"The 'openai' package is required for the '{provider}' provider.") from error
        return OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=client_timeout_seconds())

    return get_client(provider, fingerprint(api_key, base_url), create)


def _retry_after(error: Any) -> Optional[float]:
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return float(headers.get(RETRY_AFTER_HEADER))
    except (TypeError, ValueError):
        return None


def translate_openai_error(error: Exception, provider: str) -> LLMError:
    """Maps the OpenAI SDK's typed exceptions onto the shared hierarchy."""
    import openai

    message = getattr(error, "message", None) or str(error)

    if isinstance(error, openai.APITimeoutError):
        return ProviderTimeoutError(message, provider=provider)
    if isinstance(error, openai.APIConnectionError):
        return ProviderUnavailableError(f"Could not reach the '{provider}' endpoint.", provider=provider)
    if isinstance(error, openai.APIStatusError):
        if getattr(error, "code", None) in CONTENT_FILTER_CODES:
            return ContentFilterError(message, provider=provider)
        return error_from_status(error.status_code, message, provider=provider, retry_after=_retry_after(error))
    # Not an SDK error: a bug on our side of the wire. Retrying would only
    # repeat (and re-bill) a call that may already have succeeded.
    return LLMError(message, provider=provider)


def embed(
    client: Any,
    model: str,
    text: Union[str, List[str]],
    *,
    dimensions: Optional[int] = None,
    task_type: Optional[str] = None,
    **kwargs: Any,
) -> Union[List[float], List[List[float]]]:
    """
    Embeds one string (returns a vector) or a list (returns a list of vectors).
    ``task_type`` is part of the neutral signature but has no equivalent on
    this protocol, so it is accepted and ignored.
    """
    inputs = [text] if isinstance(text, str) else list(text)
    if dimensions:
        kwargs["dimensions"] = dimensions

    started = time.monotonic()
    response = client.embeddings.create(model=model, input=inputs, **kwargs)
    prompt_tokens = getattr(getattr(response, "usage", None), "prompt_tokens", 0) or 0
    record_usage(EMBEDDING_MODULE_NAME, model, Usage(input_tokens=prompt_tokens), time.monotonic() - started)

    vectors = [item.embedding for item in response.data]
    return vectors[0] if isinstance(text, str) else vectors
