"""
Offline tests for the OpenAI adapter's side of the neutral contract: every
neutral option is accepted and translated to the SDK's real parameter names,
no model is ever substituted, account errors are not retried as rate limits,
and the client has a transport timeout.
"""

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
import pytest
from openai.resources import Embeddings, Images
from openai.resources.audio import Speech, Transcriptions
from openai.types import CreateEmbeddingResponse, ImagesResponse
from openai.types.audio import Transcription as SDKTranscription

from core.llm_models.client_cache import clear_clients
from core.llm_models.errors import AuthenticationError, PermissionDeniedError, RateLimitError
from core.llm_models.providers.openai.client import build_client
from core.llm_models.schemas import MediaPart
from core.llm_models.timeouts import client_timeout_seconds
from test_provider_openai_support import client, provider  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]

REQUEST = httpx.Request("POST", "https://api.openai.com/v1/x")
WAV = MediaPart(type="audio", mime_type="audio/wav", data="aGVsbG8=")


def _binds(method, kwargs: dict) -> None:
    """Fails like the real SDK would on an unknown keyword argument."""
    inspect.signature(method).bind(None, **kwargs)


def test_every_neutral_option_reaches_the_real_sdk_names(provider, client):
    client.images.generate.return_value = ImagesResponse.model_validate({"created": 1, "data": [{"b64_json": "aGk="}]})
    provider.generate_image("a cat", model="openai/gpt-image-1", n=2, size="1024x1024")
    sent = client.images.generate.call_args.kwargs
    assert (sent["model"], sent["n"], sent["size"]) == ("gpt-image-1", 2, "1024x1024")
    _binds(Images.generate, sent)

    client.audio.speech.create.return_value = SimpleNamespace(content=b"RIFF")
    audio = provider.synthesize_speech("hi", model="gpt-4o-mini-tts", voice="nova", format="wav", speed=1.5)
    sent = client.audio.speech.create.call_args.kwargs
    assert (sent["response_format"], sent["speed"], sent["voice"]) == ("wav", 1.5, "nova")
    assert audio.mime_type == "audio/wav"
    _binds(Speech.create, sent)

    client.audio.transcriptions.create.return_value = SDKTranscription(text="hi")
    provider.transcribe(WAV, model="whisper-1", language="en")
    sent = client.audio.transcriptions.create.call_args.kwargs
    assert sent["language"] == "en"
    _binds(Transcriptions.create, sent)

    client.embeddings.create.return_value = CreateEmbeddingResponse.model_validate({
        "data": [{"embedding": [0.1], "index": 0, "object": "embedding"}], "model": "m", "object": "list",
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    })
    with patch("core.llm_models.providers.openai_compat.client.record_usage"):
        provider.embed_content("x", model="text-embedding-3-small", dimensions=256, task_type="RETRIEVAL_QUERY")
    sent = client.embeddings.create.call_args.kwargs
    assert sent["dimensions"] == 256 and "task_type" not in sent
    _binds(Embeddings.create, sent)


def test_media_calls_use_the_configured_model_never_a_hidden_default(provider, client):
    client.images.generate.return_value = ImagesResponse.model_validate({"created": 1, "data": []})
    client.audio.speech.create.return_value = SimpleNamespace(content=b"x")
    client.audio.transcriptions.create.return_value = "text"
    provider.generate_image("a cat")
    provider.synthesize_speech("hi")
    provider.transcribe(WAV)
    for method in (client.images.generate, client.audio.speech.create, client.audio.transcriptions.create):
        assert method.call_args.kwargs["model"] == provider.model_name == "gpt-4o"


@pytest.mark.parametrize("status, code, expected", [
    (429, "insufficient_quota", PermissionDeniedError),
    (429, "billing_not_active", PermissionDeniedError),
    (401, "invalid_api_key", AuthenticationError),
    (429, "rate_limit_exceeded", RateLimitError),
])
def test_account_errors_are_not_rate_limits(provider, status, code, expected):
    error = openai.APIStatusError("nope", response=httpx.Response(status, request=REQUEST),
                                  body={"code": code, "type": code, "message": "nope"})
    translated = provider.translate_error(error)
    assert type(translated) is expected
    assert translated.retryable == (expected is RateLimitError)


def test_client_has_the_shared_timeout():
    clear_clients()
    with patch("openai.OpenAI") as sdk_client:
        build_client("dummy-key-for-timeout")
    assert sdk_client.call_args.kwargs["timeout"] == client_timeout_seconds()
    clear_clients()
