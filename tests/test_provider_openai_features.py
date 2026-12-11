"""Offline unit tests for the OpenAI provider's optional features."""

from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
import pytest
from openai.types import CreateEmbeddingResponse, FileObject, ImagesResponse, Model
from openai.types.audio import TranscriptionVerbose

from core.llm_models.capabilities import Capability
from core.llm_models.client_cache import clear_clients
from core.llm_models.errors import AuthenticationError, InvalidRequestError
from core.llm_models.providers.openai.client import build_client
from core.llm_models.schemas import MediaPart
from core.modules.base import Base
from test_provider_openai_support import client, provider  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]

WAV = MediaPart(type="audio", mime_type="audio/wav", data="aGVsbG8=")


def test_capabilities_cover_the_optional_features(provider):
    for capability in (Capability.EMBEDDINGS, Capability.FILES, Capability.SPEECH, Capability.TOKEN_COUNTING):
        assert provider.supports(capability)


def test_client_reads_optional_account_settings():
    secrets = {"OPENAI_BASE_URL": "https://proxy.test/v1", "OPENAI_ORG_ID": "org-1", "OPENAI_PROJECT_ID": "proj-1"}
    clear_clients()
    with patch("core.llm_models.providers.openai.client.get_secret",
               side_effect=lambda key, raise_error=True: secrets.get(key)):
        sdk_client = build_client("dummy")
    clear_clients()
    assert (sdk_client.organization, sdk_client.project, sdk_client.max_retries) == ("org-1", "proj-1", 0)
    assert str(sdk_client.base_url).startswith("https://proxy.test/v1")


def test_embeddings_single_and_batch_with_dimensions(provider, client):
    client.embeddings.create.return_value = CreateEmbeddingResponse.model_validate({
        "object": "list", "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
                 {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]}],
        "usage": {"prompt_tokens": 3, "total_tokens": 3},
    })
    with patch("core.llm_models.providers.openai_compat.client.record_usage"):
        assert provider.embed_content("a", model="openai/text-embedding-3-small", dimensions=2) == [0.1, 0.2]
        assert provider.embed_content(["a", "b"], model="text-embedding-3-small") == [[0.1, 0.2], [0.3, 0.4]]
    first = client.embeddings.create.call_args_list[0].kwargs
    assert first == {"model": "text-embedding-3-small", "input": ["a"], "dimensions": 2}


def test_generate_image_from_b64_and_url(provider, client):
    client.images.generate.return_value = ImagesResponse.model_validate({
        "created": 1, "output_format": "jpeg", "data": [{"b64_json": "aGVsbG8="}, {"url": "https://img.test/1"}],
    })
    images = provider.generate_image("a cat", model="gpt-image-1", size="1024x1024", quality="high", n=2,
                                     background="opaque")
    assert images[0].data == "aGVsbG8=" and images[0].mime_type == "image/jpeg" and images[1].url == "https://img.test/1"
    assert client.images.generate.call_args.kwargs == {
        "prompt": "a cat", "model": "gpt-image-1", "size": "1024x1024", "quality": "high", "n": 2, "background": "opaque",
    }


def test_synthesize_speech(provider, client):
    client.audio.speech.create.return_value = SimpleNamespace(content=b"OggS-bytes")
    audio = provider.synthesize_speech("hello", model="gpt-4o-mini-tts", voice="nova", format="opus", instructions="calm")
    assert audio.type == "audio" and audio.mime_type == "audio/opus" and audio.to_bytes() == b"OggS-bytes"
    assert client.audio.speech.create.call_args.kwargs == {
        "input": "hello", "model": "gpt-4o-mini-tts", "voice": "nova", "response_format": "opus", "instructions": "calm",
    }


def test_transcribe_with_segments(provider, client):
    client.audio.transcriptions.create.return_value = TranscriptionVerbose.model_validate({
        "text": "hi there", "language": "english", "duration": 1.5,
        "segments": [{"id": 0, "seek": 0, "start": 0.0, "end": 1.5, "text": "hi there", "tokens": [1],
                      "temperature": 0.0, "avg_logprob": -0.1, "compression_ratio": 1.0, "no_speech_prob": 0.0}],
    })
    result = provider.transcribe(WAV, model="whisper-1", response_format="verbose_json")
    assert (result.text, result.language, result.duration_seconds) == ("hi there", "english", 1.5)
    assert result.segments[0]["end"] == 1.5
    sent = client.audio.transcriptions.create.call_args.kwargs
    assert sent["file"] == ("audio.wav", b"hello", "audio/wav") and sent["model"] == "whisper-1"


def test_transcribe_plain_text_and_url_rejection(provider, client):
    client.audio.transcriptions.create.return_value = "just text"
    assert provider.transcribe(WAV, response_format="text").text == "just text"
    with pytest.raises(InvalidRequestError):
        provider.transcribe(MediaPart(type="audio", url="https://a.test/x.mp3"))


def test_files_upload_and_delete(provider, client):
    client.files.create.return_value = FileObject.model_validate({
        "id": "file-1", "bytes": 5, "created_at": 1, "filename": "a.pdf", "object": "file",
        "purpose": "user_data", "status": "processed",
    })
    reference = provider.upload_file(b"hello", "application/pdf", name="a.pdf")
    assert (reference.id, reference.size_bytes, reference.provider) == ("file-1", 5, "openai")
    assert client.files.create.call_args.kwargs == {"file": ("a.pdf", b"hello", "application/pdf"), "purpose": "user_data"}
    provider.upload_file(b"x", "application/jsonl", purpose="batch")
    assert client.files.create.call_args.kwargs["purpose"] == "batch"
    provider.delete_file("file-1")
    client.files.delete.assert_called_once_with("file-1")


def test_list_models(provider, client):
    client.models.list.return_value = [Model(id="gpt-5", created=1, object="model", owned_by="openai")]
    models = provider.list_models()
    assert models[0].id == "gpt-5" and models[0].details["owned_by"] == "openai"


def test_count_tokens_uses_only_accepted_parameters(provider, client):
    client.responses.input_tokens.count.return_value = SimpleNamespace(input_tokens=42)
    module = Base(prompt="hi", system_prompt="sys", max_tokens=99, temperature=0.3, metadata={"a": "b"})
    assert provider.count_tokens(module, model="gpt-4o") == 42
    sent = client.responses.input_tokens.count.call_args.kwargs
    assert sent["model"] == "gpt-4o" and sent["instructions"] == "sys" and sent["input"][0]["role"] == "user"
    assert not {"max_output_tokens", "temperature", "metadata"} & set(sent)


def test_auxiliary_errors_are_translated(provider, client):
    raw = httpx.Response(401, request=httpx.Request("GET", "https://api.openai.com/v1/models"))
    client.models.list.side_effect = openai.AuthenticationError("bad key", response=raw, body=None)
    with pytest.raises(AuthenticationError) as caught:
        provider.list_models()
    assert caught.value.provider == "openai"
