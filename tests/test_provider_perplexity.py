"""Offline unit tests for PerplexityProvider on the shared Chat Completions contract."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.providers.perplexity.provider import PerplexityProvider
from core.modules.base import Base
from test_provider_vllm_support import chunk, completion, sent, texts

pytestmark = [pytest.mark.providers, pytest.mark.unit]

MODEL = "sonar-pro"


@pytest.fixture
def client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def provider(client):
    with patch("core.llm_models.providers.perplexity.provider.get_secret", return_value="key") as secret, \
            patch("core.llm_models.providers.perplexity.provider.build_client", return_value=client) as build:
        yield PerplexityProvider(api_key=None, base=Base(model=MODEL))
        build.assert_called_once_with("perplexity", "key", "https://api.perplexity.ai")
        secret.assert_called_once_with("PERPLEXITY_KEY", raise_error=False)


def run(provider, model=MODEL, **fields):
    return provider.generate(Base(prompt="hi", max_retries=1, **fields), model=model)


def test_search_filters_and_options_in_extra_body(provider, client):
    client.chat.completions.create.return_value = completion("ok")
    run(provider, search_domain_filter=["a.com"], search_recency_filter="week", return_citations=True,
        provider_options={"search_mode": "academic", "return_related_questions": True})
    assert sent(client)["extra_body"] == {
        "search_domain_filter": ["a.com"], "search_recency_filter": "week", "return_citations": True,
        "search_mode": "academic", "return_related_questions": True,
    }


def test_citations_from_search_results_and_urls(provider, client):
    client.chat.completions.create.return_value = completion("ok", search_results=[{"url": "http://a", "title": "A"}])
    assert [(c.url, c.title) for c in run(provider).citations] == [("http://a", "A")]
    client.chat.completions.create.return_value = completion("ok", citations=["http://b"])
    assert [c.url for c in run(provider).citations] == ["http://b"]


def test_schema_uses_json_schema_and_plain_json_sends_no_format(provider, client):
    class Answer(BaseModel):
        value: int

    client.chat.completions.create.return_value = completion('{"value": 1}')
    assert run(provider, structure=Answer).parsed == Answer(value=1)
    assert sent(client)["response_format"]["type"] == "json_schema"
    run(provider, response_mime_type="application/json")
    assert "response_format" not in sent(client)


def test_reasoning_effort_only_for_deep_research(provider, client):
    client.chat.completions.create.return_value = completion("ok")
    run(provider, model="sonar-deep-research", reasoning_budget="high")
    assert sent(client)["reasoning_effort"] == "high"
    run(provider, reasoning_budget="high")
    assert "reasoning_effort" not in sent(client)


def test_inline_think_tags_become_reasoning(provider, client):
    client.chat.completions.create.return_value = completion("<think>why</think>because")
    response = run(provider, model="sonar-reasoning-pro")
    assert response.text == "because" and response.reasoning == "why"


def test_stream_emits_text_and_citations(provider, client):
    client.chat.completions.create.return_value = iter([
        chunk("he"), chunk("llo", finish_reason="stop", citations=["http://c"]),
    ])
    events = list(provider.stream(Base(prompt="hi", max_retries=1), model=MODEL))
    assert texts(events, "text") == "hello"
    assert events[-1].response.citations[0].url == "http://c"


def test_embeddings_unsupported_and_judge_uses_structure(provider, client):
    with pytest.raises(UnsupportedFeatureError):
        provider.embed_content("text")
    client.chat.completions.create.return_value = completion('{"score": 9, "reasoning": "good", "improvements": "none"}')
    verdict = provider.evaluate_response("2+2?", "4")
    assert verdict.score == 9
    assert sent(client)["response_format"]["type"] == "json_schema"
