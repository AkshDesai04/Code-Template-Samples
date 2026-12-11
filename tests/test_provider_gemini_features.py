"""
Offline unit tests for Gemini's optional features: embeddings, token counting,
model listing, files, media generation, transcription and context caching.
"""

from unittest.mock import patch

import pytest
from google.genai import types

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.providers.gemini import embeddings, media_handler
from core.llm_models.schemas import MediaPart
from core.modules.base import Base
from tests.test_provider_gemini_support import make_provider, response, text_response, usage

pytestmark = [pytest.mark.providers, pytest.mark.unit]


def _embedding(values: list[float], tokens: int | None = None) -> types.ContentEmbedding:
    statistics = types.ContentEmbeddingStatistics(token_count=tokens) if tokens is not None else None
    return types.ContentEmbedding(values=values, statistics=statistics)


def test_embed_single_text_uses_defaults_and_counts_tokens():
    provider, client = make_provider(model="gemini/gemini-embedding-001")
    client.models.embed_content.return_value = types.EmbedContentResponse(embeddings=[_embedding([0.1, 0.2])])
    client.models.count_tokens.return_value = types.CountTokensResponse(total_tokens=4)

    with patch.object(embeddings, "record_usage") as record:
        assert provider.embed_content("hello") == [0.1, 0.2]

    sent = client.models.embed_content.call_args.kwargs
    assert sent["model"] == "gemini-embedding-001" and sent["contents"] == ["hello"]
    assert sent["config"].task_type == "RETRIEVAL_DOCUMENT" and sent["config"].output_dimensionality == 1536
    module_name, model, usage_out, _ = record.call_args.args
    assert (module_name, model, usage_out.input_tokens) == ("Embedding", "gemini-embedding-001", 4)


def test_embed_batches_and_prefers_reported_tokens():
    provider, client = make_provider()
    texts = [f"t{index}" for index in range(embeddings.EMBED_BATCH_SIZE + 1)]
    client.models.embed_content.side_effect = lambda model, contents, config: types.EmbedContentResponse(
        embeddings=[_embedding([1.0], tokens=2) for _ in contents],
    )
    with patch.object(embeddings, "record_usage") as record:
        vectors = provider.embed_content(texts, task_type="RETRIEVAL_QUERY", dimensions=0)

    assert len(vectors) == len(texts) and client.models.embed_content.call_count == 2
    assert client.models.embed_content.call_args.kwargs["config"].output_dimensionality is None
    assert record.call_args.args[2].input_tokens == 2 * len(texts)
    client.models.count_tokens.assert_not_called()


def test_count_tokens_per_backend():
    provider, client = make_provider()
    client.models.count_tokens.return_value = types.CountTokensResponse(total_tokens=12)
    assert provider.count_tokens(Base(prompt="hi", system_prompt="sys")) == 12
    contents = client.models.count_tokens.call_args.kwargs["contents"]
    assert [content.parts[0].text for content in contents] == ["sys", "hi"]

    vertex, vertex_client = make_provider(vertex=True)
    vertex_client.models.count_tokens.return_value = types.CountTokensResponse(total_tokens=9)
    assert vertex.count_tokens(Base(prompt="hi", system_prompt="sys")) == 9
    assert vertex_client.models.count_tokens.call_args.kwargs["config"].system_instruction == "sys"


def test_list_models():
    provider, client = make_provider()
    client.models.list.return_value = [types.Model(
        name="models/gemini-2.5-pro", display_name="Gemini 2.5 Pro", input_token_limit=1_048_576,
        output_token_limit=65_536, supported_actions=["generateContent"],
    )]
    [info] = provider.list_models()
    assert (info.id, info.provider, info.context_window) == ("gemini-2.5-pro", "google", 1_048_576)


def test_upload_media_polls_files_api_and_inlines_on_vertex():
    provider, client = make_provider()
    client.files.upload.return_value = types.File(name="files/a", state="PROCESSING")
    client.files.get.return_value = types.File(name="files/a", uri="https://f/a", mime_type="video/mp4", state="ACTIVE")
    with patch.object(media_handler.time, "sleep"):
        media = provider.upload_media(b"video", "video/mp4")
    assert (media.type, media.file_id, media.name) == ("video", "https://f/a", "files/a")

    vertex, vertex_client = make_provider(vertex=True)
    inline = vertex.upload_media(b"img", "image/png")
    assert inline.to_bytes() == b"img" and inline.mime_type == "image/png"
    vertex_client.files.upload.assert_not_called()


def test_upload_and_delete_file():
    provider, client = make_provider()
    client.files.upload.return_value = types.File(name="files/b", uri="https://f/b", mime_type="application/pdf",
                                                  size_bytes=3, state="ACTIVE", display_name="doc.pdf")
    reference = provider.upload_file(b"pdf", "application/pdf", name="doc.pdf")
    assert (reference.id, reference.uri, reference.name) == ("files/b", "https://f/b", "doc.pdf")
    provider.delete_file("https://generativelanguage.googleapis.com/v1beta/files/b")
    client.files.delete.assert_called_once_with(name="files/b")

    vertex, _ = make_provider(vertex=True)
    with pytest.raises(UnsupportedFeatureError):
        vertex.upload_file(b"x", "text/plain")


def test_generate_image_routes_by_model_name():
    provider, client = make_provider()
    client.models.generate_images.return_value = types.GenerateImagesResponse(generated_images=[
        types.GeneratedImage(image=types.Image(image_bytes=b"img", mime_type="image/jpeg")),
    ])
    [image] = provider.generate_image("a cat", model="imagen-4.0-generate-001", n=1)
    assert image.mime_type == "image/jpeg"
    assert client.models.generate_images.call_args.kwargs["config"].number_of_images == 1

    client.models.generate_content.return_value = response(
        types.Part(inline_data=types.Blob(data=b"png", mime_type="image/png")), usage_metadata=usage(),
    )
    [native] = provider.generate_image("a dog", model="gemini/gemini-2.5-flash-image")
    sent = client.models.generate_content.call_args.kwargs
    assert sent["model"] == "gemini-2.5-flash-image" and sent["config"].response_modalities == ["TEXT", "IMAGE"]
    assert native.to_bytes() == b"png"


def test_synthesize_speech_wraps_pcm_in_wav():
    provider, client = make_provider()
    client.models.generate_content.return_value = response(
        types.Part(inline_data=types.Blob(data=b"\x00\x01" * 10, mime_type="audio/L16;codec=pcm;rate=24000")),
        usage_metadata=usage(),
    )
    audio = provider.synthesize_speech("Hello", model="gemini-2.5-flash-preview-tts", voice="Puck")
    sent = client.models.generate_content.call_args.kwargs
    assert sent["model"] == "gemini-2.5-flash-preview-tts" and sent["config"].response_modalities == ["AUDIO"]
    assert sent["config"].speech_config.voice_config.prebuilt_voice_config.voice_name == "Puck"
    assert audio.mime_type == "audio/wav" and audio.to_bytes()[:4] == b"RIFF"


def test_transcribe_sends_audio_with_instruction():
    provider, client = make_provider()
    client.models.generate_content.return_value = text_response(" hello world ")
    result = provider.transcribe(MediaPart.from_bytes(b"mp3", "audio/mp3"), language="English")
    parts = client.models.generate_content.call_args.kwargs["contents"][0].parts
    assert parts[0].inline_data.mime_type == "audio/mp3" and "English" in parts[1].text
    assert result.text == "hello world" and result.language == "English"


def test_create_and_delete_cache():
    provider, client = make_provider()
    client.caches.create.return_value = types.CachedContent(name="cachedContents/xyz")
    name = provider.create_cache(Base(prompt="long document", system_prompt="sys"), ttl="600s")
    assert name == "cachedContents/xyz"
    config = client.caches.create.call_args.kwargs["config"]
    assert config.ttl == "600s" and config.system_instruction == "sys"
    provider.delete_cache(name)
    client.caches.delete.assert_called_once_with(name="cachedContents/xyz")
