"""
Unit tests for core.modules.base (Base module prompt configuration schema).
"""

from typing import List
from pydantic import BaseModel
import pytest

from core.modules.base import (
    DEFAULT_CANDIDATE_COUNT,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TOOL_ROUNDS,
    DEFAULT_MODELS,
    DEFAULT_STREAM,
    Base,
)


class SampleStructure(BaseModel):
    title: str
    items: List[str]


@pytest.mark.llm
@pytest.mark.unit
def test_base_default_values():
    module = Base()
    assert module.prompt is None
    assert module.system_prompt is None
    assert module.structure is None
    assert module.model is None
    assert module.models == DEFAULT_MODELS
    assert module.stream == DEFAULT_STREAM
    assert module.candidate_count == DEFAULT_CANDIDATE_COUNT
    assert module.max_retries == DEFAULT_MAX_RETRIES
    assert module.max_tool_rounds == DEFAULT_MAX_TOOL_ROUNDS
    assert module.messages is None
    assert module.provider_options == {}


@pytest.mark.llm
@pytest.mark.unit
def test_base_leaves_provider_defaults_unset():
    """Sampling is opt-in: several current models reject these parameters."""
    module = Base()
    for field_name in ("temperature", "top_p", "top_k", "presence_penalty", "frequency_penalty",
                       "logprobs", "response_mime_type", "max_tokens", "seed"):
        assert getattr(module, field_name) is None


@pytest.mark.llm
@pytest.mark.unit
def test_base_custom_values():
    module = Base(
        prompt="Explain quantum computing",
        system_prompt="You are a physics expert.",
        structure=SampleStructure,
        model="openai/gpt-4o",
        temperature=0.7,
        max_tokens=500,
        reasoning_budget="high",
        return_reasoning=True,
        stop_sequences=["END", "STOP"],
        search_domain_filter=["arxiv.org"],
    )

    assert module.prompt == "Explain quantum computing"
    assert module.system_prompt == "You are a physics expert."
    assert module.structure == SampleStructure
    assert module.model == "openai/gpt-4o"
    assert module.temperature == 0.7
    assert module.max_tokens == 500
    assert module.reasoning_budget == "high"
    assert module.return_reasoning is True
    assert module.stop_sequences == ["END", "STOP"]
    assert module.search_domain_filter == ["arxiv.org"]


@pytest.mark.llm
@pytest.mark.unit
def test_base_subclassing():
    class CustomPrompt(Base):
        prompt: str = "Subclassed Prompt"
        model: str = "anthropic/claude-3-5-sonnet"
        stream: bool = True

    cp = CustomPrompt()
    assert cp.prompt == "Subclassed Prompt"
    assert cp.model == "anthropic/claude-3-5-sonnet"
    assert cp.stream is True
