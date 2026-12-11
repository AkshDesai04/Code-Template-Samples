"""Offline unit tests for the Responses API path of the OpenAI provider."""

import pytest
from pydantic import BaseModel

from core.llm_models.errors import ContentFilterError, RateLimitError
from core.llm_models.schemas import MediaPart, Message, TextPart, ToolCall, ToolDefinition, ToolResult
from core.modules.base import Base
from test_provider_openai_support import (  # noqa: F401
    call_item, client, event, provider, reasoning_item, response, responses_sent, run, text_item,
)

pytestmark = [pytest.mark.providers, pytest.mark.unit]

RESPONSES = {"api": "responses"}
PNG = MediaPart(type="image", mime_type="image/png", data="aGVsbG8=")
PDF = MediaPart(type="document", mime_type="application/pdf", data="aGVsbG8=", name="a.pdf")
URL_CITATION = {"type": "url_citation", "url": "https://x.test", "title": "X", "start_index": 0, "end_index": 2}


class Answer(BaseModel):
    value: int


def call(provider, client, *items, model="gpt-5", **fields):
    client.responses.create.return_value = response(*(items or [text_item("ok")]))
    fields["provider_options"] = {**RESPONSES, **fields.get("provider_options", {})}
    result = run(provider, model=model, **fields)
    return result, responses_sent(client)


def test_messages_system_media_and_sampling(provider, client):
    history = [Message(role="user", content=[PNG, PDF, TextPart(text="look")]), Message(role="assistant", content="ok")]
    _, sent = call(provider, client, model="gpt-4.1", system_prompt="sys", messages=history, temperature=0.1,
                   max_tokens=30, stop_sequences=["x"], seed=1, cache_key="k", metadata={"a": "b"})
    assert sent["instructions"] == "sys" and sent["max_output_tokens"] == 30 and sent["temperature"] == 0.1
    assert sent["prompt_cache_key"] == "k" and sent["metadata"] == {"a": "b"}
    assert not {"stop", "seed", "reasoning", "api"} & set(sent)
    user, assistant, prompt = sent["input"]
    assert user["content"] == [
        {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8=", "detail": "auto"},
        {"type": "input_file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,aGVsbG8="},
        {"type": "input_text", "text": "look"},
    ]
    assert assistant == {"role": "assistant", "content": "ok"}
    assert prompt == {"role": "user", "content": [{"type": "input_text", "text": "hi"}]}


def test_file_ids_and_audio_rejection(provider, client):
    image = MediaPart(type="image", file_id="file-1")
    _, sent = call(provider, client, messages=[Message(role="user", content=[image])])
    assert sent["input"][0]["content"][0] == {"type": "input_image", "file_id": "file-1", "detail": "auto"}
    audio = MediaPart(type="audio", mime_type="audio/wav", data="aGVsbG8=")
    with pytest.raises(Exception, match="audio"):
        call(provider, client, messages=[Message(role="user", content=[audio])])


def test_reasoning_tools_and_options(provider, client):
    tool = ToolDefinition(name="add", description="adds")
    native = {"type": "web_search"}
    _, sent = call(provider, client, reasoning_budget="high", return_reasoning=True, temperature=0.5,
                   tools=[tool, native], tool_choice="add", parallel_tool_calls=False, service_tier="flex",
                   provider_options={"store": False, "include": ["reasoning.encrypted_content"],
                                     "reasoning": {"summary": "detailed"}, "custom_flag": 1})
    assert sent["reasoning"] == {"effort": "high", "summary": "detailed"}
    assert "temperature" not in sent
    assert sent["tools"] == [{"type": "function", "name": "add", "description": "adds",
                              "parameters": {"type": "object", "properties": {}}, "strict": False}, native]
    assert sent["tool_choice"] == {"type": "function", "name": "add"} and sent["parallel_tool_calls"] is False
    assert sent["service_tier"] == "flex" and sent["store"] is False
    assert sent["include"] == ["reasoning.encrypted_content"] and sent["extra_body"] == {"custom_flag": 1}


def test_structured_formats(provider, client):
    _, sent = call(provider, client, text_item('{"value": 1}'), structure=Answer)
    text_format = sent["text"]["format"]
    assert text_format["type"] == "json_schema" and text_format["strict"] is True and text_format["name"] == "Answer"
    _, sent = call(provider, client, text_item("{}"), structure=True, provider_options={"text": {"verbosity": "low"}})
    assert sent["text"] == {"format": {"type": "json_object"}, "verbosity": "low"}


def test_tool_round_trip_replays_output_items(provider, client):
    def add(a: int, b: int) -> int:
        return a + b

    first = response(reasoning_item("plan"), call_item("c1", "add", '{"a": 2, "b": 3}'))
    client.responses.create.side_effect = [first, response(text_item("5"))]
    result = provider.generate(Base(prompt="2+3", tools=[add], provider_options=RESPONSES), model="gpt-5")
    replayed = client.responses.create.call_args_list[1].kwargs["input"]
    assert [item.get("type") for item in replayed[1:]] == ["reasoning", "function_call", "function_call_output"]
    assert replayed[-1] == {"type": "function_call_output", "call_id": "c1", "output": "5"}
    assert result.text == "5" and result.usage.output_tokens == 40


def test_foreign_assistant_turns_are_rebuilt(provider, client):
    messages = [
        Message(role="user", content="q"),
        Message(role="assistant", content=[ToolCall(id="c9", name="f", arguments={"x": 1})], provider="anthropic",
                provider_content=[{"type": "thinking"}]),
        Message(role="tool", content=[ToolResult(tool_call_id="c9", content="boom", is_error=True)]),
    ]
    _, sent = call(provider, client, messages=messages)
    assert sent["input"][1] == {"type": "function_call", "call_id": "c9", "name": "f", "arguments": '{"x": 1}'}
    assert sent["input"][2]["output"] == "Error: boom"


def test_parsing_text_reasoning_citations_usage(provider, client):
    result, _ = call(provider, client, reasoning_item("step one", "step two"), text_item("hi", [URL_CITATION]))
    assert result.text == "hi" and result.reasoning == "step one\nstep two"
    assert result.citations[0].url == "https://x.test" and result.citations[0].end_index == 2
    usage = result.usage
    assert (usage.input_tokens, usage.cached_tokens, usage.cache_write_tokens, usage.reasoning_tokens) == (60, 30, 10, 12)
    assert result.message.provider == "openai" and result.message.provider_content[1]["type"] == "message"
    assert result.response_id == "resp_1" and result.finish_reason == "stop"


def test_parsing_images_and_incomplete_status(provider, client):
    image = {"type": "image_generation_call", "id": "ig_1", "status": "completed", "result": "aGVsbG8="}
    client.responses.create.return_value = response(image, text_item("cut"), status="incomplete",
                                                    incomplete="max_output_tokens")
    result = run(provider, model="gpt-5", tools=[{"type": "image_generation", "output_format": "webp"}],
                 provider_options=RESPONSES)
    assert result.media[0].mime_type == "image/webp" and result.media[0].data == "aGVsbG8="
    assert result.finish_reason == "length"


def test_refusal_and_failed_responses(provider, client):
    refusal = {"type": "message", "id": "m", "role": "assistant", "status": "completed",
               "content": [{"type": "refusal", "refusal": "no"}]}
    client.responses.create.return_value = response(refusal)
    with pytest.raises(ContentFilterError):
        run(provider, model="gpt-5", provider_options=RESPONSES)
    client.responses.create.return_value = response(status="failed",
                                                    error={"code": "rate_limit_exceeded", "message": "slow"})
    with pytest.raises(RateLimitError):
        run(provider, model="gpt-5", provider_options=RESPONSES, max_retries=1)


def test_streaming_maps_events(provider, client):
    final = response(reasoning_item("think"), text_item("Hello", [URL_CITATION]), call_item("c1", "f", '{"a": 1}'))
    client.responses.create.return_value = iter([
        event("response.created", response=final.model_dump()),
        event("response.reasoning_summary_text.delta", delta="think", item_id="rs_1", output_index=0, summary_index=0),
        event("response.output_text.delta", delta="Hel", item_id="m", output_index=1, content_index=0, logprobs=[]),
        event("response.output_text.delta", delta="lo", item_id="m", output_index=1, content_index=0, logprobs=[]),
        event("response.output_item.done", output_index=2, item=call_item("c1", "f", '{"a": 1}')),
        event("response.completed", response=final.model_dump()),
    ])
    events = list(provider.stream(Base(prompt="hi", provider_options=RESPONSES, max_retries=1), model="gpt-5"))
    kinds = [e.type for e in events]
    assert kinds == ["reasoning", "text", "text", "tool_call", "usage", "citation", "done"]
    done = events[-1].response
    assert done.text == "Hello" and done.reasoning == "think" and done.tool_calls[0].arguments == {"a": 1}
    assert done.finish_reason == "tool_calls" and done.usage.cached_tokens == 30
    assert done.message.provider_content[0]["type"] == "reasoning"
    assert responses_sent(client)["stream"] is True


def test_stream_error_event_raises(provider, client):
    client.responses.create.return_value = iter([event("error", code="rate_limit_exceeded", message="slow")])
    with pytest.raises(RateLimitError):
        list(provider.stream(Base(prompt="hi", provider_options=RESPONSES, max_retries=1), model="gpt-5"))
