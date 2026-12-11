"""
Offline unit tests for GeminiProvider: construction, the generate path end to
end against a mocked client, tool-loop replay and error translation.
"""

from unittest.mock import MagicMock, patch

import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import types

from core.llm_models.capabilities import Capability
from core.llm_models.client_cache import clear_clients
from core.llm_models.errors import (
    AuthenticationError, ContentFilterError, InvalidRequestError, ModelNotFoundError,
    ProviderTimeoutError, ProviderUnavailableError, RateLimitError,
)
from core.llm_models.providers.gemini import client as client_module
from core.llm_models.providers.gemini.provider import GeminiProvider
from core.modules.base import Base
from tests.test_provider_gemini_support import make_provider, response, text_response, usage

pytestmark = [pytest.mark.providers, pytest.mark.unit]


@pytest.fixture(autouse=True)
def fresh_client_cache():
    clear_clients()
    yield
    clear_clients()


def test_api_key_client_is_built_once_with_sdk_retries_off():
    with patch.object(client_module, "get_gemini_key_type", return_value="GEMINI_KEY"), \
            patch.object(client_module, "get_secret", return_value="env-key"), \
            patch.object(client_module.genai, "Client") as client_class:
        first = GeminiProvider(api_key=None, base=Base(model="gemini/gemini-2.5-flash"))
        second = GeminiProvider(api_key=None, base=Base(model="gemini/gemini-2.5-flash"))

    assert first.uses_vertex is False and first.api_key == "env-key"
    assert first.client is second.client
    client_class.assert_called_once()
    kwargs = client_class.call_args.kwargs
    assert kwargs["api_key"] == "env-key"
    assert kwargs["http_options"].retry_options.attempts == 1


def test_vertex_client_uses_service_account():
    credentials = MagicMock()
    with patch.object(client_module, "get_gemini_key_type", return_value="SERVICE_ACC_JSON"), \
            patch.object(client_module, "load_gemini_service_account_credentials", return_value=credentials), \
            patch.object(client_module, "resolve_gemini_project", return_value="proj-1"), \
            patch.object(client_module, "resolve_gemini_location", return_value="us-central1"), \
            patch.object(client_module.genai, "Client") as client_class:
        provider = GeminiProvider(api_key=None, base=Base(model="gemini/gemini-2.5-pro"))

    assert provider.uses_vertex is True and provider.api_key is None
    kwargs = client_class.call_args.kwargs
    assert (kwargs["vertexai"], kwargs["project"], kwargs["location"]) == (True, "proj-1", "us-central1")
    assert kwargs["credentials"] is credentials


def test_capabilities_cover_the_gemini_feature_set():
    assert GeminiProvider.name == "google"
    for capability in (Capability.STREAMING, Capability.REASONING, Capability.EMBEDDINGS, Capability.FILES):
        assert GeminiProvider.supports(capability)


def test_generate_returns_normalised_response():
    provider, client = make_provider()
    client.models.generate_content.return_value = text_response("Hi there")

    result = provider.generate(Base(prompt="Hello"))

    assert result.text == "Hi there" and result.provider == "google"
    assert result.model == "gemini-2.5-flash" and result.usage.input_tokens == 10
    sent = client.models.generate_content.call_args.kwargs
    assert sent["model"] == "gemini-2.5-flash"
    assert sent["contents"][0].parts[0].text == "Hello"


def test_model_response_parses_structured_output():
    from pydantic import BaseModel

    class Answer(BaseModel):
        value: int

    provider, client = make_provider()
    client.models.generate_content.return_value = text_response('{"value": 7}')
    assert provider.model_response(Base(prompt="Seven?", structure=Answer)) == Answer(value=7)


def test_tool_loop_replays_native_content_with_thought_signature():
    def get_weather(city: str) -> str:
        return f"Sunny in {city}"

    call = types.Part(function_call=types.FunctionCall(name="get_weather", args={"city": "Paris"}),
                      thought_signature=b"sig")
    provider, client = make_provider()
    client.models.generate_content.side_effect = [response(call, usage_metadata=usage()), text_response("Sunny.")]

    result = provider.generate(Base(prompt="Weather?", tools=[get_weather]))

    assert result.text == "Sunny." and result.usage.input_tokens == 20
    contents = client.models.generate_content.call_args_list[1].kwargs["contents"]
    assert contents[1].role == "model" and contents[1].parts[0].thought_signature == b"sig"
    function_response = contents[2].parts[0].function_response
    assert function_response.name == "get_weather" and function_response.id is None
    assert function_response.response == {"output": "Sunny in Paris"}


def test_blocked_prompt_raises_content_filter():
    provider, client = make_provider()
    client.models.generate_content.return_value = types.GenerateContentResponse(
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY"),
    )
    with pytest.raises(ContentFilterError):
        provider.generate(Base(prompt="blocked"))


def _api_error(code: int, headers: dict | None = None) -> genai_errors.APIError:
    payload = {"error": {"code": code, "message": "boom", "status": "STATUS"}}
    return genai_errors.APIError(code, payload, httpx.Response(code, headers=headers or {}))


@pytest.mark.parametrize("error, expected", [
    (_api_error(400), InvalidRequestError),
    (_api_error(401), AuthenticationError),
    (_api_error(404), ModelNotFoundError),
    (_api_error(429), RateLimitError),
    (_api_error(503), ProviderUnavailableError),
    (httpx.ReadTimeout("slow"), ProviderTimeoutError),
    (httpx.ConnectError("down"), ProviderUnavailableError),
    (ValueError("labels parameter is not supported in Gemini API."), InvalidRequestError),
])
def test_translate_error_maps_types(error, expected):
    provider, _ = make_provider()
    assert type(provider.translate_error(error)) is expected


def test_translate_error_reads_retry_after():
    provider, _ = make_provider()
    translated = provider.translate_error(_api_error(429, {"retry-after": "7"}))
    assert translated.retryable and translated.retry_after == 7.0


def test_rate_limit_is_retried_then_succeeds():
    provider, client = make_provider()
    client.models.generate_content.side_effect = [_api_error(429, {"retry-after": "0.001"}), text_response("ok")]
    assert provider.generate(Base(prompt="hi")).text == "ok"
    assert client.models.generate_content.call_count == 2
