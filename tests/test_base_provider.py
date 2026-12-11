"""
Unit tests for the provider-independent behaviour in LLMProvider: retries,
tool execution, structured output, reasoning extraction, streaming and the
legacy ``model_response`` shapes. Uses the ScriptedProvider from conftest.
"""

import pytest
from pydantic import BaseModel

from core.llm_models.capabilities import Capability
from core.llm_models.errors import (
    ContentFilterError,
    EmptyResponseError,
    InvalidRequestError,
    StructuredOutputError,
    UnsupportedFeatureError,
)
from core.llm_models.schemas import LLMResponse, MediaPart, ToolCall, ToolDefinition, Usage
from core.modules.base import Base

pytestmark = [pytest.mark.llm, pytest.mark.unit]


class Answer(BaseModel):
    value: int


def double(x: int) -> int:
    """Double a number."""
    return x * 2


def explode() -> str:
    raise RuntimeError("boom")


def module(**overrides) -> Base:
    return Base(prompt="hi", model="m", **overrides)


def text(value: str, **fields) -> LLMResponse:
    return LLMResponse(text=value, usage=Usage(input_tokens=2, output_tokens=1), **fields)


def calls(*tool_calls: ToolCall) -> LLMResponse:
    return LLMResponse(tool_calls=list(tool_calls), finish_reason="tool_calls", usage=Usage(input_tokens=2, output_tokens=1))


def test_generate_fills_provider_model_and_message(scripted_provider):
    response = scripted_provider([text("hello")], module()).generate(module())
    assert (response.provider, response.model, response.text) == ("scripted", "m", "hello")
    assert response.message.role == "assistant" and response.message.text == "hello"


def test_transient_errors_are_retried_then_succeed(scripted_provider):
    provider = scripted_provider([ConnectionError("down"), text("ok")], module())
    assert provider.generate(module()).text == "ok"
    assert len(provider.requests) == 2


def test_non_retryable_errors_are_not_retried(scripted_provider):
    provider = scripted_provider([InvalidRequestError("bad"), text("never")], module())
    with pytest.raises(InvalidRequestError):
        provider.generate(module())
    assert len(provider.requests) == 1


def test_attempts_are_bounded_by_max_retries(scripted_provider):
    provider = scripted_provider([ConnectionError("down")] * 5, module())
    with pytest.raises(Exception, match="down"):
        provider.generate(module(), max_retries=2)
    assert len(provider.requests) == 2


def test_empty_response_is_retried_and_refusal_is_not(scripted_provider):
    provider = scripted_provider([LLMResponse(), text("ok")], module())
    assert provider.generate(module()).text == "ok"

    refused = scripted_provider([LLMResponse(finish_reason="refusal")], module())
    with pytest.raises(ContentFilterError):
        refused.generate(module())

    always_empty = scripted_provider([LLMResponse()] * 3, module())
    with pytest.raises(EmptyResponseError):
        always_empty.generate(module())


def test_structured_output_is_parsed_and_validated(scripted_provider):
    provider = scripted_provider([text('```json\n{"value": 7}\n```')], module())
    assert provider.generate(module(structure=Answer)).parsed == Answer(value=7)

    invalid = scripted_provider([text('{"value": "x"}')] * 3, module())
    with pytest.raises(StructuredOutputError):
        invalid.generate(module(structure=Answer))


def test_inline_think_tags_become_reasoning(scripted_provider):
    response = scripted_provider([text("<think>plan</think>answer")], module()).generate(module())
    assert (response.text, response.reasoning) == ("answer", "plan")


def test_callable_tools_run_automatically_and_usage_is_summed(scripted_provider):
    script = [calls(ToolCall(id="1", name="double", arguments={"x": 4})), text("8")]
    provider = scripted_provider(script, module())
    response = provider.generate(module(tools=[double]))

    assert response.text == "8"
    assert response.usage.input_tokens == 4
    followup = provider.requests[1].messages
    assert followup[-2].tool_calls[0].name == "double"
    assert followup[-1].role == "tool" and followup[-1].tool_results[0].content == "8"


def test_failing_tool_is_reported_to_the_model_not_raised(scripted_provider):
    provider = scripted_provider([calls(ToolCall(id="1", name="explode")), text("recovered")], module())
    assert provider.generate(module(tools=[explode])).text == "recovered"
    result = provider.requests[1].messages[-1].tool_results[0]
    assert result.is_error and "boom" in result.content


def test_declared_tools_are_returned_to_the_caller(scripted_provider):
    declared = ToolDefinition(name="remote")
    provider = scripted_provider([calls(ToolCall(id="1", name="remote"))], module())
    response = provider.generate(module(tools=[declared]))
    assert response.finish_reason == "tool_calls" and len(provider.requests) == 1
    # The legacy call returns the whole response when the answer is tool calls.
    again = scripted_provider([calls(ToolCall(id="1", name="remote"))], module())
    assert again.model_response(module(tools=[declared])).tool_calls[0].name == "remote"


def test_tool_rounds_are_capped(scripted_provider):
    script = [calls(ToolCall(id=str(i), name="double", arguments={"x": 1})) for i in range(5)]
    provider = scripted_provider(script, module())
    provider.generate(module(tools=[double], max_tool_rounds=2))
    assert len(provider.requests) == 3


def test_stream_yields_events_and_a_final_response(scripted_provider):
    events = list(scripted_provider([["he", "llo"]], module()).stream(module()))
    assert [event.type for event in events] == ["text", "text", "usage", "done"]
    assert events[-1].response.text == "hello" and events[-1].response.provider == "scripted"


def test_stream_open_is_retried(scripted_provider):
    provider = scripted_provider([ConnectionError("down"), ["ok"]], module())
    assert list(provider.stream(module()))[-1].response.text == "ok"


def test_model_response_legacy_shapes(scripted_provider):
    assert scripted_provider([text("plain")], module()).model_response(module()) == "plain"
    with_reasoning = scripted_provider([text("a", reasoning="why")], module())
    assert with_reasoning.model_response(module(), return_reasoning=True) == ["a", "why"]
    structured = scripted_provider([text('{"value": 1}')], module())
    assert structured.model_response(module(structure=Answer)) == Answer(value=1)
    assert list(scripted_provider([["a", "b"]], module()).model_response(module(), stream=True)) == ["a", "b"]
    streamed = scripted_provider([["a", "b"]], module()).model_response(module(), stream=True, return_reasoning=True)
    assert list(streamed) == [["a", ""], ["b", ""]]


def test_optional_features_default_to_unsupported(scripted_provider):
    provider = scripted_provider([], module())
    assert not provider.supports(Capability.EMBEDDINGS)
    for call in (lambda: provider.embed_content("x"), provider.list_models, lambda: provider.count_tokens(module()),
                 lambda: provider.generate_image("x"), lambda: provider.upload_file(b"x", "text/plain")):
        with pytest.raises(UnsupportedFeatureError):
            call()
    with pytest.raises(NotImplementedError):
        provider.transcribe(MediaPart.from_bytes(b"x", "audio/wav"))
    assert provider.upload_media(b"abc", "image/png").type == "image"


def test_evaluate_response_uses_structured_output(scripted_provider):
    provider = scripted_provider([text('{"score": 8, "reasoning": "good"}')], module())
    result = provider.evaluate_response("prompt", "output")
    assert result.score == 8 and provider.requests[0].structure is not None
