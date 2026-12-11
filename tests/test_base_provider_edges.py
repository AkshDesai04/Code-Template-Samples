"""
Unit tests for LLMProvider edge cases: opt-in think-tag handling, truncated
structured output, paused turns and judge isolation.
"""

import pytest
from pydantic import BaseModel

from core.llm_models.errors import StructuredOutputError
from core.llm_models.router import ModelRouter
from core.llm_models.schemas import LLMResponse, Usage
from core.llm_models.timeouts import DEFAULT_CLIENT_TIMEOUT_SECONDS, client_timeout_seconds
from core.modules.base import Base

pytestmark = [pytest.mark.llm, pytest.mark.unit]


class Answer(BaseModel):
    value: int


def double(x: int) -> int:
    """Double a number."""
    return x * 2


def module(**overrides) -> Base:
    return Base(prompt="hi", model="m", **overrides)


def text(value: str, **fields) -> LLMResponse:
    return LLMResponse(text=value, usage=Usage(input_tokens=2, output_tokens=1), **fields)


def test_think_tags_are_left_alone_unless_the_provider_opts_in(scripted_provider, monkeypatch):
    monkeypatch.setattr(scripted_provider, "inline_reasoning_tags", False)
    response = scripted_provider([text("Use <reasoning>tags</reasoning> here.")], module()).generate(module())
    assert response.text == "Use <reasoning>tags</reasoning> here." and response.reasoning is None


def test_truncated_structured_output_is_not_retried(scripted_provider):
    provider = scripted_provider([text('{"value": ', finish_reason="length"), text('{"value": 1}')], module())
    with pytest.raises(StructuredOutputError):
        provider.generate(module(structure=Answer))
    assert len(provider.requests) == 1


def test_paused_response_may_be_empty(scripted_provider):
    response = scripted_provider([LLMResponse(finish_reason="pause")], module()).generate(module())
    assert response.finish_reason == "pause"


def test_judge_does_not_inherit_the_callers_module(scripted_provider):
    caller = module(system_prompt="secret persona", tools=[double], max_tokens=5)
    provider = scripted_provider([text('{"score": 8, "reasoning": "good"}')], caller)
    provider.evaluate_response("prompt", "output")
    request = provider.requests[0]
    assert request.system is None and not request.tools and request.max_tokens is None


def test_router_strips_the_prefix_from_an_explicit_embedding_model(scripted_provider, monkeypatch):
    seen = {}
    provider = scripted_provider([], module())
    monkeypatch.setattr(provider, "embed_content", lambda text, **kwargs: seen.update(kwargs) or [0.1])
    monkeypatch.setattr(ModelRouter, "_build_provider", lambda self, name, mod: provider)
    ModelRouter().embed_content("x", module=module(), model="ollama/nomic-embed-text")
    assert seen["model"] == "nomic-embed-text"


def test_client_timeout_falls_back_on_bad_values(monkeypatch):
    monkeypatch.setenv("LLM_CLIENT_TIMEOUT_SECONDS", "45")
    assert client_timeout_seconds() == 45.0
    for bad in ("abc", "0", "-3"):
        monkeypatch.setenv("LLM_CLIENT_TIMEOUT_SECONDS", bad)
        assert client_timeout_seconds() == DEFAULT_CLIENT_TIMEOUT_SECONDS
