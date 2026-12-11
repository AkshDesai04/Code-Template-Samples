"""
Offline tests for the Gemini adapter's side of the neutral contract: neutral
options are translated (or ignored) without config validation errors, no model
is substituted, account errors are classified as such, uploads are not
retried, and the client carries a transport timeout.
"""

from unittest.mock import patch

import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import types

from core.llm_models.client_cache import clear_clients
from core.llm_models.errors import (
    AuthenticationError, InvalidRequestError, PermissionDeniedError, ProviderUnavailableError,
)
from core.llm_models.providers.gemini import client as client_module
from core.llm_models.providers.gemini import embeddings, media_handler
from core.llm_models.providers.gemini.media_generation import aspect_ratio
from core.llm_models.schemas import MediaPart
from core.llm_models.timeouts import client_timeout_seconds
from core.modules.base import Base
from tests.test_provider_gemini_support import make_provider, response, text_response, usage

pytestmark = [pytest.mark.providers, pytest.mark.unit]

PCM = types.Part(inline_data=types.Blob(data=b"\x00\x01" * 4, mime_type="audio/L16;codec=pcm;rate=24000"))
IMAGE = types.Part(inline_data=types.Blob(data=b"png", mime_type="image/png"))


def test_every_neutral_option_is_accepted_and_translated():
    provider, client = make_provider()
    client.models.generate_images.return_value = types.GenerateImagesResponse(generated_images=[])
    provider.generate_image("a cat", model="imagen-4.0-generate-001", n=3, size="1920x1080")
    config = client.models.generate_images.call_args.kwargs["config"]
    assert (config.number_of_images, config.aspect_ratio) == (3, "16:9")

    client.models.generate_content.return_value = response(IMAGE, usage_metadata=usage())
    provider.generate_image("a dog", model="gemini-2.5-flash-image", n=2, size="1024x1024")
    assert client.models.generate_content.call_args.kwargs["config"].image_config.aspect_ratio == "1:1"

    client.models.generate_content.return_value = response(PCM, usage_metadata=usage())
    audio = provider.synthesize_speech("hi", model="gemini-2.5-flash-preview-tts", voice="Puck", format="mp3", speed=2.0)
    assert audio.mime_type == "audio/wav"

    client.models.generate_content.return_value = text_response("hola")
    result = provider.transcribe(MediaPart.from_bytes(b"mp3", "audio/mp3"), model="gemini-2.5-flash", language="es")
    assert result.text == "hola" and result.language == "es"

    client.models.embed_content.return_value = types.EmbedContentResponse(embeddings=[])
    with patch.object(embeddings, "record_usage"):
        provider.embed_content(["x"], model="gemini-embedding-001", dimensions=256, task_type="RETRIEVAL_QUERY")
    config = client.models.embed_content.call_args.kwargs["config"]
    assert (config.output_dimensionality, config.task_type) == (256, "RETRIEVAL_QUERY")


@pytest.mark.parametrize("size, expected", [
    ("1024x1024", "1:1"), ("768x1024", "3:4"), ("16:9", "16:9"), ("1000x300", None), ("large", None), (None, None),
])
def test_size_maps_only_onto_supported_aspect_ratios(size, expected):
    assert aspect_ratio(size) == expected


def test_media_calls_use_the_configured_model_never_a_hidden_default():
    provider, client = make_provider(model="gemini/gemini-2.5-flash")
    client.models.generate_content.return_value = response(IMAGE, usage_metadata=usage())
    provider.generate_image("a dog")
    assert client.models.generate_content.call_args.kwargs["model"] == "gemini-2.5-flash"
    client.models.generate_content.return_value = response(PCM, usage_metadata=usage())
    provider.synthesize_speech("hi")
    assert client.models.generate_content.call_args.kwargs["model"] == "gemini-2.5-flash"


def _api_error(code: int, status: str, message: str = "boom", reason: str | None = None,
               retry_after: str = "0.001") -> genai_errors.APIError:
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}] if reason else []
    payload = {"error": {"code": code, "message": message, "status": status, "details": details}}
    # A tiny Retry-After keeps retried calls fast.
    return genai_errors.APIError(code, payload, httpx.Response(code, headers={"retry-after": retry_after}))


@pytest.mark.parametrize("error, expected", [
    (_api_error(400, "INVALID_ARGUMENT", "API key not valid.", "API_KEY_INVALID"), AuthenticationError),
    (_api_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."), AuthenticationError),
    (_api_error(403, "PERMISSION_DENIED", "denied", "BILLING_DISABLED"), PermissionDeniedError),
    (_api_error(400, "FAILED_PRECONDITION", "Please enable billing on project 1."), PermissionDeniedError),
    (_api_error(400, "INVALID_ARGUMENT", "Unknown field 'x'."), InvalidRequestError),
    (_api_error(503, "UNAVAILABLE", "billing backend busy"), ProviderUnavailableError),
])
def test_account_conditions_are_not_client_faults(error, expected):
    provider, _ = make_provider()
    assert type(provider.translate_error(error)) is expected


def test_upload_is_sent_once_and_only_status_reads_are_retried():
    provider, client = make_provider()
    client.files.upload.side_effect = _api_error(503, "UNAVAILABLE")
    with pytest.raises(ProviderUnavailableError):
        provider.upload_file(b"pdf", "application/pdf")
    assert client.files.upload.call_count == 1

    client.files.upload.side_effect = None
    client.files.upload.return_value = types.File(name="files/a", state="PROCESSING")
    client.files.get.side_effect = [
        _api_error(503, "UNAVAILABLE"), types.File(name="files/a", uri="https://f/a", state="ACTIVE"),
    ]
    with patch.object(media_handler.time, "sleep"):
        reference = provider.upload_file(b"pdf", "application/pdf")
    assert reference.uri == "https://f/a" and client.files.upload.call_count == 2 and client.files.get.call_count == 2


def test_client_has_the_shared_timeout_in_milliseconds():
    clear_clients()
    with patch.object(client_module, "get_gemini_key_type", return_value="GEMINI_KEY"), \
            patch.object(client_module, "get_secret", return_value="timeout-key"), \
            patch.object(client_module.genai, "Client") as client_class:
        from core.llm_models.providers.gemini.provider import GeminiProvider
        GeminiProvider(api_key=None, base=Base(model="gemini/gemini-2.5-flash"))
    assert client_class.call_args.kwargs["http_options"].timeout == int(client_timeout_seconds() * 1000)
    clear_clients()
