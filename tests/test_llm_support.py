"""
Unit tests for the small shared building blocks: retry, structured-output
helpers, errors, the client cache, the provider registry, media adaptation and
the router's normalised entry points.
"""

from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from core.llm_models import client_cache
from core.llm_models.base_provider import LLMProvider
from core.llm_models.errors import (
    AllModelsFailedError,
    InvalidRequestError,
    ProviderUnavailableError,
    RateLimitError,
    StructuredOutputError,
    UnsupportedFeatureError,
    error_from_status,
)
from core.llm_models.registry import get_provider_class, register_provider, registered_providers
from core.llm_models.retry import MAX_DELAY_SECONDS, backoff_delay, call_with_retry
from core.llm_models.router import ModelRouter
from core.llm_models.schemas import LLMResponse, MediaPart, TextPart
from core.llm_models.structured import json_schema_for, parse_structured, schema_name_for, strictify_schema
from core.llm_models.utils.media_adapt import adapt_parts
from core.modules.base import Base

pytestmark = [pytest.mark.llm, pytest.mark.unit]


class Answer(BaseModel):
    value: int
    note: str | None = None


def translate(error: Exception) -> ProviderUnavailableError:
    return ProviderUnavailableError(str(error))


def test_backoff_honours_retry_after_and_is_capped():
    assert backoff_delay(1, retry_after=2.5) == 2.5
    assert backoff_delay(1, retry_after=10_000) == MAX_DELAY_SECONDS
    assert all(0 <= backoff_delay(attempt) <= MAX_DELAY_SECONDS for attempt in range(1, 12))


def test_retry_stops_on_non_retryable_and_preserves_cause():
    operation = MagicMock(side_effect=[RateLimitError("slow down"), InvalidRequestError("bad")])
    with pytest.raises(InvalidRequestError):
        call_with_retry(operation, translate=translate, max_attempts=5, sleep=lambda s: None)
    assert operation.call_count == 2

    original = ValueError("raw")
    with pytest.raises(ProviderUnavailableError) as raised:
        call_with_retry(MagicMock(side_effect=original), translate=translate, max_attempts=1)
    assert raised.value.__cause__ is original


@pytest.mark.parametrize("status, retryable", [(400, False), (401, False), (404, False), (429, True), (500, True), (503, True), (None, True)])
def test_error_from_status(status, retryable):
    error = error_from_status(status, "message", provider="p")
    assert error.retryable is retryable and error.provider == "p"


def test_error_hierarchy_keeps_builtin_compatibility():
    assert issubclass(UnsupportedFeatureError, NotImplementedError)
    assert issubclass(AllModelsFailedError, RuntimeError)


def test_structured_helpers():
    assert json_schema_for(Answer)["properties"]["value"]["type"] == "integer"
    assert json_schema_for({"type": "object"}) == {"type": "object"}
    assert json_schema_for(True) is None
    assert schema_name_for(Answer) == "Answer"
    assert schema_name_for({"title": "My Schema!"}) == "My_Schema_"

    strict = strictify_schema(Answer.model_json_schema())
    assert strict["additionalProperties"] is False and set(strict["required"]) == {"value", "note"}
    assert "additionalProperties" not in Answer.model_json_schema()

    assert parse_structured('{"value": 2}', Answer) == Answer(value=2)
    assert parse_structured('{"a": 1}', {"type": "object"}) == {"a": 1}
    with pytest.raises(StructuredOutputError):
        parse_structured("not json", Answer)


def test_client_cache_builds_once_and_never_keys_on_the_secret():
    factory = MagicMock(return_value=object())
    key = client_cache.fingerprint("sk-secret", "https://example.test")
    first = client_cache.get_client("p", key, factory)
    assert client_cache.get_client("p", key, factory) is first
    assert factory.call_count == 1 and "sk-secret" not in key


def test_registry_resolves_lazily_and_rejects_unknown():
    assert {"google", "openai", "anthropic", "ollama", "vllm"} <= set(registered_providers())
    with pytest.raises(ValueError, match="Unsupported provider"):
        get_provider_class("nope")
    with pytest.raises(ValueError):
        register_provider("bad", "no_colon_path")


def test_media_adaptation():
    text_file = MediaPart.from_bytes(b"col1,col2", "text/csv")
    image = MediaPart.from_bytes(b"\x89PNG", "image/png")
    adapted = adapt_parts([TextPart(text="q"), image, text_file], frozenset({"image"}), "p")
    assert adapted[1] is image and "col1,col2" in adapted[2].text

    with pytest.raises(UnsupportedFeatureError):
        adapt_parts([MediaPart.from_bytes(b"RIFF", "audio/wav")], frozenset({"image"}), "p")
    with pytest.raises(UnsupportedFeatureError):
        adapt_parts([MediaPart(type="document", url="https://example.test/a.pdf")], frozenset({"image"}), "p")


def test_router_generate_falls_back_and_explicit_model_does_not():
    module = Base(prompt="hi", models=["openai/a", "gemini/b"])
    failing, working = MagicMock(spec=LLMProvider), MagicMock(spec=LLMProvider)
    failing.generate.side_effect = RuntimeError("down")
    working.generate.return_value = LLMResponse(text="ok")
    build = lambda name, mod: failing if name.endswith("/a") else working

    with patch.object(ModelRouter, "_build_provider", side_effect=build):
        assert ModelRouter().generate(module).text == "ok"
        assert working.generate.call_args.kwargs["model"] == "b"
        with pytest.raises(RuntimeError, match="down"):
            ModelRouter().generate(module, model="openai/a")

    with patch.object(ModelRouter, "_build_provider", return_value=failing):
        with pytest.raises(AllModelsFailedError):
            ModelRouter().generate(module)
