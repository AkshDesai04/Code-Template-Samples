"""Offline unit tests for response parsing, streaming, errors, pulling and embeddings."""


import httpx
import ollama
import pytest

from core.llm_models.errors import (
    InvalidRequestError, ModelNotFoundError, ProviderTimeoutError, ProviderUnavailableError, RateLimitError,
)
from core.llm_models.schemas import ToolDefinition
from core.modules.base import Base
from test_provider_ollama_support import chat_response, client, provider, secrets, sent  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]

MISSING = ollama.ResponseError("model 'x' not found", 404)


def generate(provider, **fields):
    return provider.generate(Base(prompt="hi", max_retries=1, **fields), model="llama3")


def test_text_usage_and_finish_reason(provider, client):
    client.chat.return_value = chat_response("hello", done_reason="length", prompt=7, output=9)
    response = generate(provider)
    assert response.text == "hello" and response.finish_reason == "length"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (7, 9)


def test_thinking_field_and_inline_tags_become_reasoning(provider, client):
    client.chat.return_value = chat_response("<think>inline</think>answer", thinking="native")
    response = generate(provider)
    assert response.text == "answer"
    assert response.reasoning == "native\ninline"


def test_tool_calls_get_stable_ids(provider, client):
    client.chat.return_value = chat_response("", tool_calls=[("add", {"a": 1}), ("add", {"a": 1})])
    first = generate(provider, tools=[ToolDefinition(name="add")])
    client.chat.return_value = chat_response("", tool_calls=[("add", {"a": 1}), ("add", {"a": 1})])
    second = generate(provider, tools=[ToolDefinition(name="add")])
    ids = [call.id for call in first.tool_calls]
    assert first.finish_reason == "tool_calls" and len(set(ids)) == 2
    assert ids == [call.id for call in second.tool_calls]


def test_python_tools_run_automatically(provider, client):
    def add(a: int, b: int) -> int:
        """Adds."""
        return a + b

    client.chat.side_effect = [chat_response("", tool_calls=[("add", {"a": 1, "b": 2})]), chat_response("3")]
    response = generate(provider, tools=[add])
    assert response.text == "3"
    assert sent(client)["messages"][-1] == {"role": "tool", "content": "3", "tool_name": "add"}


def test_stream_routes_thinking_inline_tags_and_usage(provider, client):
    client.chat.return_value = iter([
        chat_response("", thinking="hm", done=False),
        chat_response("<thi", done=False),
        chat_response("nk>deep</think>hel", done=False),
        chat_response("lo", done=True, prompt=2, output=4),
    ])
    events = list(provider.stream(Base(prompt="hi"), model="llama3"))
    kinds = [event.type for event in events]
    assert kinds[-1] == "done" and "usage" in kinds
    assert "".join(e.text for e in events if e.type == "text") == "hello"
    assert "".join(e.text for e in events if e.type == "reasoning") == "hmdeep"
    final = events[-1].response
    assert final.usage.output_tokens == 4 and final.reasoning == "hmdeep"
    assert final.message.provider_content == {"thinking": "hm"}


def test_stream_collects_tool_calls(provider, client):
    client.chat.return_value = iter([chat_response("", tool_calls=[("add", {"a": 1})], done=True)])
    events = list(provider.stream(Base(prompt="hi"), model="llama3"))
    assert [e.type for e in events if e.type == "tool_call"] == ["tool_call"]
    assert events[-1].response.finish_reason == "tool_calls"


@pytest.mark.parametrize("error, expected", [
    (ollama.ResponseError("slow down", 429), RateLimitError),
    (ollama.ResponseError("bad", 400), InvalidRequestError),
    (ollama.ResponseError("boom", 500), ProviderUnavailableError),
    (ConnectionError("Failed to connect"), ProviderUnavailableError),
    (httpx.ReadTimeout("t"), ProviderTimeoutError),
])
def test_error_translation(provider, error, expected):
    assert isinstance(provider.translate_error(error), expected)


def test_connection_error_names_host_without_credentials(secrets, provider):
    provider.host = "https://user:hunter2@ollama.internal:8443/path"
    message = provider.translate_error(ConnectionError("x")).message
    assert "ollama.internal:8443" in message and "hunter2" not in message


def test_missing_model_is_not_pulled_by_default(provider, client):
    client.chat.side_effect = MISSING
    with pytest.raises(ModelNotFoundError, match="ollama pull"):
        generate(provider)
    client.pull.assert_not_called()


@pytest.mark.parametrize("flag", ["1", "true", "YES"])
def test_missing_model_is_pulled_when_enabled(secrets, provider, client, flag):
    secrets["OLLAMA_AUTO_PULL"] = flag
    client.chat.side_effect = [MISSING, chat_response("ok")]
    assert generate(provider).text == "ok"
    client.pull.assert_called_once_with("llama3")


def test_stream_pulls_before_first_output(secrets, provider, client):
    secrets["OLLAMA_AUTO_PULL"] = "1"

    def failing():
        raise MISSING
        yield

    client.chat.side_effect = [failing(), iter([chat_response("hi")])]
    events = list(provider.stream(Base(prompt="x"), model="llama3"))
    assert events[-1].response.text == "hi"
    client.pull.assert_called_once()


def test_embeddings_batch_dimensions_and_pull(secrets, provider, client):
    secrets["OLLAMA_AUTO_PULL"] = "true"
    vectors = ollama.EmbedResponse(model="m", embeddings=[[0.1, 0.2], [0.3, 0.4]], prompt_eval_count=6)
    client.embed.side_effect = [MISSING, vectors]
    assert provider.embed_content(["a", "b"], model="nomic", dimensions=2) == [[0.1, 0.2], [0.3, 0.4]]
    client.embed.assert_called_with(model="nomic", input=["a", "b"], dimensions=2)
    client.pull.assert_called_once_with("nomic")


def test_embedding_single_text_returns_one_vector(provider, client):
    client.embed.return_value = ollama.EmbedResponse(model="m", embeddings=[[1.0]], prompt_eval_count=1)
    assert provider.embed_content("a", model="nomic") == [1.0]


def test_list_and_running_models(provider, client):
    client.list.return_value = ollama.ListResponse(models=[ollama.ListResponse.Model(model="llama3:8b", size=10)])
    client.ps.return_value = ollama.ProcessResponse(models=[ollama.ProcessResponse.Model(model="llama3:8b", context_length=8192)])
    assert provider.list_models()[0].id == "llama3:8b"
    assert provider.running_models()[0].context_window == 8192


def test_client_gets_bearer_header_when_key_is_set(secrets):
    from core.llm_models.client_cache import clear_clients
    from core.llm_models.providers.ollama.provider import OllamaProvider
    from unittest.mock import patch
    clear_clients()
    secrets["OLLAMA_KEY"] = "k-123"
    with patch("ollama.Client") as sdk_client:
        OllamaProvider(api_key=None, base=Base(model="llama3"))
    sdk_client.assert_called_once_with(host="http://localhost:11434", headers={"Authorization": "Bearer k-123"},
                                       timeout=600.0)
    clear_clients()
