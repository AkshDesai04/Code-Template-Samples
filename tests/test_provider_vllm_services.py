"""Offline unit tests for vLLM errors and its non-chat endpoints."""

from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import MagicMock

import httpx
import openai
import pytest

from core.llm_models.errors import ProviderUnavailableError, RateLimitError, UnsupportedFeatureError
from core.llm_models.schemas import MediaPart
from core.modules.base import Base
from test_provider_vllm_support import client, completion, provider, run, secrets  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]

REQUEST = httpx.Request("POST", "http://gpu/v1/chat/completions")


def test_rate_limit_is_translated_and_retried(provider, client, monkeypatch):
    monkeypatch.setattr("core.llm_models.retry.time.sleep", lambda _: None)
    limited = openai.RateLimitError("slow", response=httpx.Response(429, request=REQUEST), body=None)
    client.chat.completions.create.side_effect = [limited, completion("ok")]
    assert provider.generate(Base(prompt="hi", max_retries=2), model="m").text == "ok"


def test_connection_failure_is_unavailable(provider):
    error = provider.translate_error(openai.APIConnectionError(request=REQUEST))
    assert isinstance(error, ProviderUnavailableError) and error.provider == "vllm"
    assert isinstance(provider.translate_error(openai.RateLimitError("x", response=httpx.Response(429, request=REQUEST), body=None)), RateLimitError)


def test_embed_single_and_batch(provider, client):
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[1.0]), SimpleNamespace(embedding=[2.0])], usage=SimpleNamespace(prompt_tokens=2),
    )
    assert provider.embed_content(["a", "b"], model="e") == [[1.0], [2.0]]
    assert provider.embed_content("a", model="e", dimensions=8) == [1.0]
    assert client.embeddings.create.call_args.kwargs["dimensions"] == 8


def test_count_tokens_posts_to_server_root(provider, client):
    client.post.return_value = {"count": 11, "tokens": []}
    assert provider.count_tokens(Base(prompt="hi"), model="m") == 11
    url, = client.post.call_args.args
    body = client.post.call_args.kwargs["body"]
    assert url == "http://localhost:8000/tokenize" and body["model"] == "m" and body["messages"][-1]["content"] == "hi"
    assert client.post.call_args.kwargs["cast_to"] == Dict[str, Any]


def test_list_models_surfaces_context_window(provider, client):
    client.models.list.return_value = [SimpleNamespace(id="a", max_model_len=4096), SimpleNamespace(id="b")]
    models = provider.list_models()
    assert [(m.id, m.context_window, m.provider) for m in models] == [("a", 4096, "vllm"), ("b", None, "vllm")]


def test_rerank_and_score(provider, client):
    client.post.return_value = {"results": [{"index": 1, "document": {"text": "b"}, "relevance_score": 0.9}]}
    assert provider.rerank("q", ["a", "b"], top_n=1) == [{"index": 1, "score": 0.9, "text": "b"}]
    assert client.post.call_args.args == ("http://localhost:8000/rerank",)
    assert client.post.call_args.kwargs["body"] == {"model": "m", "query": "q", "documents": ["a", "b"], "top_n": 1}
    client.post.return_value = {"data": [{"index": 1, "score": 0.2}, {"index": 0, "score": 0.7}]}
    assert provider.score("q", ["a", "b"]) == [0.7, 0.2]
    assert client.post.call_args.args == ("http://localhost:8000/score",)


def test_transcribe_json_and_text(provider, client):
    audio = MediaPart.from_bytes(b"RIFF", "audio/wav", name="a.wav")
    client.audio.transcriptions.create.return_value = SimpleNamespace(text="hello", language="en", duration=1.5, segments=None)
    result = provider.transcribe(audio, model="whisper", language="en")
    assert (result.text, result.language, result.duration_seconds) == ("hello", "en", 1.5)
    assert client.audio.transcriptions.create.call_args.kwargs["file"] == ("a.wav", b"RIFF", "audio/wav")
    client.audio.transcriptions.create.return_value = "plain"
    assert provider.transcribe(audio).text == "plain"


def test_unsupported_features_raise_cleanly(provider):
    with pytest.raises(UnsupportedFeatureError):
        provider.generate_image("cat")
