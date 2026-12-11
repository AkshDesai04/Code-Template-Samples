"""
Offline tests for AnthropicProvider error translation and the auxiliary
endpoints: token counting, model listing and the Files API.
"""

import sys
import types
from unittest.mock import patch

import pytest

from core.llm_models.client_cache import clear_clients
from core.llm_models.errors import (
    AuthenticationError,
    InvalidRequestError,
    LLMError,
    ModelNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    RequestTooLargeError,
)
from core.llm_models.providers.anthropic.provider import AnthropicProvider
from core.modules.base import Base
from test_provider_anthropic_support import (  # noqa: F401
    APIConnectionError, APIStatusError, APITimeoutError, client, fake_sdk, message, provider, text,
)

pytestmark = [pytest.mark.providers, pytest.mark.unit]


@pytest.mark.parametrize("error, expected", [
    (APIStatusError(status_code=400, type="invalid_request_error"), InvalidRequestError),
    (APIStatusError(status_code=401), AuthenticationError),
    (APIStatusError(status_code=404), ModelNotFoundError),
    (APIStatusError(status_code=413), RequestTooLargeError),
    (APIStatusError(status_code=429), RateLimitError),
    (APIStatusError(status_code=529, type="overloaded_error"), ProviderUnavailableError),
    (APIStatusError(status_code=504), ProviderTimeoutError),
    # Errors inside a stream carry status 200: the error type decides.
    (APIStatusError(status_code=200, type="overloaded_error"), ProviderUnavailableError),
    (APIStatusError(status_code=200, type="rate_limit_error"), RateLimitError),
    (APITimeoutError("timed out"), ProviderTimeoutError),
    (APIConnectionError("reset"), ProviderUnavailableError),
    (ValueError("bad argument"), InvalidRequestError),
])
def test_translate_error(provider, error, expected):
    translated = provider.translate_error(error)
    assert type(translated) is expected and translated.provider == "anthropic"


def test_retry_after_header_is_honoured(provider):
    error = APIStatusError("slow down", status_code=429, headers={"retry-after": "7"})
    assert provider.translate_error(error).retry_after == 7.0
    dated = APIStatusError(status_code=429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})
    assert provider.translate_error(dated).retry_after is None


def test_transient_failures_are_retried_once_by_the_base(provider, client):
    overloaded = APIStatusError("overloaded", status_code=529, headers={"retry-after": "0.01"})
    client.messages.create.side_effect = [overloaded, message(text("ok"))]
    with patch("core.llm_models.base_provider.record_usage"):
        assert provider.generate(Base(model="claude-opus-5-5", prompt="Hi")).text == "ok"
    assert client.messages.create.call_count == 2


def test_missing_sdk_is_a_clear_non_retryable_error():
    clear_clients()
    with patch.dict(sys.modules, {"anthropic": None}):
        provider = AnthropicProvider(api_key="dummy", base=Base(model="claude-opus-5-5"))
        with pytest.raises(LLMError, match="anthropic"):
            provider.generate(Base(model="claude-opus-5-5", prompt="Hi"))
    clear_clients()


def test_count_tokens_sends_only_counting_fields(provider, client):
    client.messages.count_tokens.return_value = types.SimpleNamespace(input_tokens=42)
    count = provider.count_tokens(Base(model="claude-opus-5-5", prompt="Hi", system_prompt="S", stop_sequences=["x"]))
    kwargs = client.messages.count_tokens.call_args.kwargs
    assert count == 42
    assert kwargs["system"] == "S" and kwargs["model"] == "claude-opus-5-5"
    assert not {"max_tokens", "stop_sequences"} & set(kwargs)


def test_count_tokens_errors_are_translated(provider, client):
    client.messages.count_tokens.side_effect = APIStatusError(status_code=404)
    with pytest.raises(ModelNotFoundError):
        provider.count_tokens(Base(model="claude-opus-5-5", prompt="Hi"))


def test_list_models_reads_documented_fields(provider, client):
    client.models.list.return_value = [types.SimpleNamespace(
        id="claude-opus-5-5", display_name="Claude Opus 5.5", max_input_tokens=1_000_000, max_tokens=128_000,
        capabilities={"image_input": {"supported": True}},
    )]
    [info] = provider.list_models()
    assert (info.id, info.provider, info.display_name) == ("claude-opus-5-5", "anthropic", "Claude Opus 5.5")
    assert (info.context_window, info.max_output_tokens) == (1_000_000, 128_000)
    assert info.details["capabilities"]["image_input"]["supported"] is True


def test_files_api_upload_and_delete(provider, client):
    client.files.upload.return_value = types.SimpleNamespace(
        id="file_1", filename="a.pdf", mime_type="application/pdf", size_bytes=4)
    reference = provider.upload_file(b"%PDF", "application/pdf", "a.pdf")
    client.files.upload.assert_called_once_with(file=("a.pdf", b"%PDF", "application/pdf"))
    assert (reference.id, reference.provider, reference.size_bytes) == ("file_1", "anthropic", 4)

    provider.delete_file("file_1")
    client.files.delete.assert_called_once_with("file_1")
