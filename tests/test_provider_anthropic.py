"""
Offline tests for how AnthropicProvider builds Messages API requests, per model
family. See test_provider_anthropic_support.py for the fixtures.
"""

import pytest
from pydantic import BaseModel, Field

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.providers.anthropic.provider import AnthropicProvider
from core.llm_models.schemas import ToolDefinition
from core.modules.base import Base
from test_provider_anthropic_support import build, client, fake_sdk, provider  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]


class Answer(BaseModel):
    """An answer."""

    value: str = Field(max_length=20)
    score: int = Field(ge=0)


def get_weather(city: str) -> str:
    """Weather for a city."""
    return "sunny"


# -- Client & basics ----------------------------------------------------

def test_client_is_built_once_with_sdk_retries_disabled(fake_sdk):
    from core.llm_models.client_cache import clear_clients

    clear_clients()
    provider_a = AnthropicProvider(api_key="dummy", base=Base(model="claude-opus-5-5"))
    assert provider_a.client is provider_a.client
    fake_sdk.Anthropic.assert_called_once_with(max_retries=0, timeout=600.0, api_key="dummy")
    clear_clients()


def test_api_key_falls_back_to_secret(fake_sdk, monkeypatch):
    monkeypatch.setattr("core.llm_models.providers.anthropic.provider.get_secret", lambda key, raise_error: "env-key")
    assert AnthropicProvider(api_key=None, base=Base(model="claude-opus-5-5")).api_key == "env-key"


def test_embeddings_are_unsupported(provider):
    with pytest.raises(UnsupportedFeatureError):
        provider.embed_content("text")
    with pytest.raises(NotImplementedError):
        provider.embed_content(["a", "b"])


def test_minimal_request_has_default_max_tokens_and_bare_model():
    kwargs = build(model="anthropic/claude-opus-5-5", system_prompt="Be brief.")
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["max_tokens"] == 16_000
    assert kwargs["system"] == "Be brief."
    assert kwargs["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    assert "thinking" not in kwargs and "tool_choice" not in kwargs


def test_streaming_gets_a_larger_default_but_respects_model_ceiling():
    assert build(stream=True)["max_tokens"] == 64_000
    assert build(max_tokens=500)["max_tokens"] == 500
    assert build(model="claude-haiku-4-5", max_tokens=200_000)["max_tokens"] == 64_000


def test_sampling_and_unsupported_fields_are_dropped():
    kwargs = build(temperature=0.2, top_p=0.9, top_k=5, seed=1, presence_penalty=0.1)
    assert not {"temperature", "top_p", "top_k", "seed", "presence_penalty"} & set(kwargs)


def test_stop_service_tier_metadata_and_user():
    kwargs = build(stop="END", service_tier="auto", user="u-1", metadata={"team": "x"})
    assert kwargs["stop_sequences"] == ["END"]
    assert kwargs["service_tier"] == "auto"
    assert kwargs["metadata"] == {"user_id": "u-1"}


# -- Thinking -------------------------------------------------------------

@pytest.mark.parametrize("model, effort, expected", [
    ("claude-opus-5-5", "high", "high"),
    ("claude-opus-4-8", "xhigh", "xhigh"),
    ("claude-sonnet-4-6", "xhigh", "high"),      # no xhigh on the 4.6 line
    ("claude-sonnet-5", "minimal", "low"),       # no "minimal" level at all
    ("claude-opus-5-5", 20_000, "xhigh"),        # a budget picks the nearest effort
])
def test_adaptive_models_use_effort(model, effort, expected):
    kwargs = build(model=model, reasoning_effort=effort)
    assert kwargs["thinking"] == {"type": "adaptive"}
    assert kwargs["output_config"] == {"effort": expected}


def test_budget_models_get_budget_tokens_below_max_tokens():
    # No max_tokens from the caller: the planner may raise its own default to fit the budget.
    kwargs = build(model="claude-haiku-4-5", reasoning_budget=20_000)
    assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 20_000}
    assert kwargs["max_tokens"] == 24_096
    assert "output_config" not in kwargs                       # Haiku 4.5 has no effort
    opus = build(model="claude-opus-4-5", reasoning_effort="high")
    assert opus["thinking"] == {"type": "enabled", "budget_tokens": 8192}
    assert opus["output_config"] == {"effort": "high"}


@pytest.mark.parametrize("model, expected_thinking, expected_config", [
    ("claude-opus-5", {"type": "disabled"}, None),
    ("claude-sonnet-5-5", {"type": "between_tools"}, None),
    ("claude-opus-5-5", None, {"effort": "low"}),               # cannot be disabled
    ("claude-fable-5-2", None, {"effort": "low"}),
    ("claude-opus-4-8", None, None),                            # already off by default
    ("claude-haiku-4-5", None, None),
])
def test_reasoning_none_per_family(model, expected_thinking, expected_config):
    kwargs = build(model=model, reasoning_effort="none")
    assert kwargs.get("thinking") == expected_thinking
    assert kwargs.get("output_config") == expected_config


def test_return_reasoning_requests_summarized_display_where_needed():
    assert build(model="claude-opus-4-7", reasoning_effort="high", return_reasoning=True)["thinking"] == {
        "type": "adaptive", "display": "summarized"}
    assert build(model="claude-sonnet-5", return_reasoning=True)["thinking"]["display"] == "summarized"
    assert build(model="claude-sonnet-4-6", reasoning_effort="low", return_reasoning=True)["thinking"] == {
        "type": "adaptive"}
    assert "thinking" not in build(model="claude-opus-4-8", return_reasoning=True)


# -- Structured output ----------------------------------------------------

def test_structured_output_uses_output_config_with_strict_schema():
    kwargs = build(structure=Answer, reasoning_effort="low")
    schema = kwargs["output_config"]["format"]["schema"]
    assert kwargs["output_config"]["effort"] == "low"
    assert kwargs["output_config"]["format"]["type"] == "json_schema"
    assert schema["additionalProperties"] is False and schema["required"] == ["value", "score"]
    assert "maxLength" not in schema["properties"]["value"] and "minimum" not in schema["properties"]["score"]
    assert "tool_choice" not in kwargs and "output_format" not in kwargs


def test_structured_output_on_legacy_model_falls_back_to_prompt():
    kwargs = build(model="claude-3-5-sonnet-20241022", structure=Answer, system_prompt="Sys")
    assert "output_config" not in kwargs
    assert kwargs["system"].startswith("Sys") and '"score"' in kwargs["system"]


def test_json_mime_without_schema_adds_instruction():
    assert "JSON" in build(response_mime_type="application/json")["system"]


# -- Tools ----------------------------------------------------------------

def test_tools_native_tools_and_parallel_flag():
    native = {"type": "web_search_20260318", "name": "web_search"}
    strict = ToolDefinition(name="lookup", parameters={"type": "object", "properties": {"q": {"type": "string"}}},
                            strict=True)
    kwargs = build(tools=[get_weather, strict, native], parallel_tool_calls=False)
    weather, lookup, search = kwargs["tools"]
    assert weather["name"] == "get_weather" and weather["description"] == "Weather for a city."
    assert weather["input_schema"]["required"] == ["city"] and "strict" not in weather
    assert lookup["strict"] is True and lookup["input_schema"]["additionalProperties"] is False
    assert search is native
    assert kwargs["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}


@pytest.mark.parametrize("model, choice, expected", [
    ("claude-opus-5", "required", {"type": "any"}),
    ("claude-opus-5", "get_weather", {"type": "tool", "name": "get_weather"}),
    ("claude-opus-5-5", "required", {"type": "auto"}),          # forced choice is a 400 there
    ("claude-sonnet-5-5", "get_weather", {"type": "auto"}),
    ("claude-opus-5-5", "none", {"type": "none"}),
])
def test_tool_choice_mapping(model, choice, expected):
    assert build(model=model, tools=[get_weather], tool_choice=choice)["tool_choice"] == expected


# -- Caching & options ----------------------------------------------------

@pytest.mark.parametrize("cache, expected", [
    (True, {"type": "ephemeral"}), ("1h", {"type": "ephemeral", "ttl": "1h"}), (False, None),
])
def test_prompt_caching(cache, expected):
    assert build(cache_prompt=cache).get("cache_control") == expected


def test_options_are_merged_last():
    kwargs = build(max_tokens=100, provider_options={"max_tokens": 200, "inference_geo": "us", "betas": ["x"]})
    assert kwargs["max_tokens"] == 200 and kwargs["inference_geo"] == "us" and kwargs["betas"] == ["x"]
