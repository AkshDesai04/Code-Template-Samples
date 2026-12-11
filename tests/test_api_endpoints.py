"""
The non-chat endpoints: providers, models, embeddings, token counting,
images, speech, transcription and files.
"""

from unittest.mock import patch

import pytest

from core.llm_models.capabilities import Capability
from core.llm_models.schemas import FileReference, MediaPart, ModelInfo, Transcription
from tests.test_api_helpers import AUTH, make_client, make_settings

pytestmark = [pytest.mark.api, pytest.mark.unit]


class StubProvider:
    capabilities = frozenset({Capability.CHAT, Capability.EMBEDDINGS})


def test_providers_lists_capabilities_and_marks_broken_ones_unavailable():
    def provider_class(key):
        if key == "openai":
            raise ImportError("adapter is being rewritten")
        return StubProvider

    client, _ = make_client()
    with patch("api.routers.models.get_provider_class", side_effect=provider_class):
        providers = {item["name"]: item for item in client.get("/v1/providers", headers=AUTH).json()["providers"]}
    assert providers["openai"] == {"name": "openai", "available": False, "capabilities": []}
    assert providers["anthropic"]["capabilities"] == ["chat", "embeddings"]


def test_models_lists_the_provider_models_and_canonicalises_aliases():
    client, fake = make_client()
    fake.provider_mock.list_models.return_value = [ModelInfo(id="gemini-2.5-pro", provider="google")]
    body = client.get("/v1/models", params={"provider": "gemini"}, headers=AUTH).json()
    assert body["provider"] == "google" and body["models"][0]["id"] == "gemini-2.5-pro"
    assert fake.provider_calls[0][0] == "google"


def test_models_rejects_unknown_and_disallowed_providers():
    client, _ = make_client(make_settings(allowed_models="openai/*"))
    assert client.get("/v1/models", params={"provider": "acme"}, headers=AUTH).status_code == 404
    assert client.get("/v1/models", params={"provider": "anthropic"}, headers=AUTH).status_code == 403


def test_embeddings_single_and_batch():
    client, fake = make_client()
    fake.vectors = [0.1, 0.2]
    single = client.post("/v1/embeddings", headers=AUTH, json={"model": "openai/text-embedding-3-small", "input": "hi"})
    assert single.json() == {"model": "openai/text-embedding-3-small", "embeddings": [[0.1, 0.2]]}
    fake.vectors = [[1.0], [2.0]]
    batch = client.post("/v1/embeddings", headers=AUTH,
                        json={"model": "gemini/text-embedding-004", "input": ["a", "b"], "dimensions": 256})
    assert batch.json()["embeddings"] == [[1.0], [2.0]]
    assert fake.embed_options == {"dimensions": 256}
    assert fake.modules[-1].models == []


def test_embeddings_require_an_allowed_model():
    client, _ = make_client(make_settings(allowed_models="openai/gpt-*"))
    body = {"model": "openai/text-embedding-3-small", "input": "hi"}
    assert client.post("/v1/embeddings", headers=AUTH, json=body).status_code == 403


def test_token_count_uses_the_chat_body():
    client, fake = make_client()
    response = client.post("/v1/tokens/count", headers=AUTH, json={"prompt": "hi", "stream": True})
    assert response.json() == {"model": "openai/gpt-4o-mini", "input_tokens": 7}
    assert fake.modules[0].stream is False


def test_image_generation_is_capped_and_returns_media():
    client, fake = make_client(make_settings(max_image_count=2))
    fake.provider_mock.generate_image.return_value = [MediaPart.from_bytes(b"img", "image/png")]
    body = {"model": "openai/gpt-image-1", "prompt": "a cat", "n": 2, "size": "1024x1024"}
    result = client.post("/v1/images/generations", headers=AUTH, json=body).json()
    assert result["images"][0]["mime_type"] == "image/png"
    fake.provider_mock.generate_image.assert_called_once_with("a cat", model="gpt-image-1", n=2, size="1024x1024")
    assert client.post("/v1/images/generations", headers=AUTH, json={**body, "n": 3}).status_code == 400


def test_speech_returns_audio_bytes_with_content_type():
    client, fake = make_client()
    fake.provider_mock.synthesize_speech.return_value = MediaPart.from_bytes(b"ID3audio", "audio/mpeg")
    response = client.post("/v1/audio/speech", headers=AUTH,
                           json={"model": "openai/gpt-4o-mini-tts", "input": "hello", "voice": "alloy"})
    assert response.content == b"ID3audio"
    assert response.headers["content-type"] == "audio/mpeg"
    fake.provider_mock.synthesize_speech.assert_called_once_with("hello", model="gpt-4o-mini-tts", voice="alloy")


def test_transcription_accepts_audio_only():
    client, fake = make_client()
    fake.provider_mock.transcribe.return_value = Transcription(text="hello world", language="en")
    form = {"model": "openai/whisper-1", "language": "en"}
    ok = client.post("/v1/audio/transcriptions", headers=AUTH, data=form,
                     files={"file": ("a.mp3", b"ID3data", "audio/mpeg")})
    assert ok.json()["text"] == "hello world"
    audio = fake.provider_mock.transcribe.call_args.args[0]
    assert fake.provider_mock.transcribe.call_args.kwargs == {"model": "whisper-1", "language": "en"}
    assert audio.to_bytes() == b"ID3data" and audio.type == "audio"
    wrong = client.post("/v1/audio/transcriptions", headers=AUTH, data=form,
                        files={"file": ("a.png", b"png", "image/png")})
    assert wrong.status_code == 415


def test_unsupported_capability_maps_to_501():
    from core.llm_models.errors import UnsupportedFeatureError

    client, fake = make_client()
    fake.provider_mock.synthesize_speech.side_effect = UnsupportedFeatureError("no speech", provider="anthropic")
    response = client.post("/v1/audio/speech", headers=AUTH, json={"model": "anthropic/claude-x", "input": "hi"})
    assert response.status_code == 501 and response.json()["error"]["message"] == "no speech"


def test_file_upload_and_delete():
    client, fake = make_client()
    fake.provider_mock.upload_file.return_value = FileReference(id="files/abc", provider="google")
    created = client.post("/v1/files", headers=AUTH, data={"provider": "gemini"},
                          files={"file": ("doc.pdf", b"%PDF-1.7", "application/pdf")})
    assert created.status_code == 201 and created.json()["id"] == "files/abc"
    fake.provider_mock.upload_file.assert_called_once_with(b"%PDF-1.7", "application/pdf", name="doc.pdf")
    assert client.delete("/v1/files/google/files/abc", headers=AUTH).status_code == 204
    fake.provider_mock.delete_file.assert_called_once_with("files/abc")


@pytest.mark.parametrize("path", ["/v1/files/openai/files/%2e%2e/models", "/v1/files/openai/a//b", "/v1/files/openai/%2e%2e"])
def test_file_delete_rejects_path_traversal(path):
    client, fake = make_client()
    assert client.delete(path, headers=AUTH).status_code in (400, 404, 422)
    fake.provider_mock.delete_file.assert_not_called()
