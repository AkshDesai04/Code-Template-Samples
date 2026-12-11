"""
Offline tests for AnthropicProvider response parsing and streaming.
"""

import types
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from core.llm_models.errors import ContentFilterError
from core.modules.base import Base
from test_provider_anthropic_support import (  # noqa: F401
    Block, client, fake_sdk, message, provider, sent, text, tool_use, usage,
)

pytestmark = [pytest.mark.providers, pytest.mark.unit]

RECORD_USAGE = "core.llm_models.base_provider.record_usage"


class Answer(BaseModel):
    value: str


def get_weather(city: str) -> str:
    """Weather for a city."""
    return f"sunny in {city}"


def module(**fields) -> Base:
    return Base(model="claude-opus-5-5", prompt="Question", **fields)


@pytest.fixture(autouse=True)
def recorded_usage():
    with patch(RECORD_USAGE) as recorder:
        yield recorder


def test_parses_text_thinking_tool_calls_citations_and_usage(provider, client):
    citation = types.SimpleNamespace(type="char_location", cited_text="grass is green", document_title="Doc",
                                     start_char_index=0, end_char_index=14)
    search = Block(type="web_search_tool_result", tool_use_id="srv_1", content=[
        types.SimpleNamespace(type="web_search_result", url="https://a.example", title="A")])
    client.messages.create.return_value = message(
        Block(type="thinking", thinking="Let me think.", signature="sig"),
        text("The grass", citations=[citation]), text(" is green."),
        Block(type="server_tool_use", id="srv_1", name="web_search", input={"query": "q"}), search,
        tool_use("lookup", {"q": "x"}),
        stop_reason="tool_use", tokens=usage(100, 20, cache_read=50, cache_write=7),
    )
    response = provider.generate(module(tools=[{"type": "web_search_20260318", "name": "web_search"}]))

    assert response.text == "The grass is green."
    assert response.reasoning == "Let me think."
    assert [(call.name, call.arguments) for call in response.tool_calls] == [("lookup", {"q": "x"})]
    assert response.finish_reason == "tool_calls"
    assert response.citations[0].cited_text == "grass is green" and response.citations[0].title == "Doc"
    assert response.citations[1].url == "https://a.example"
    assert response.usage.model_dump() == {
        "input_tokens": 100, "output_tokens": 20, "cached_tokens": 50, "cache_write_tokens": 7, "reasoning_tokens": 0}
    assert response.message.provider == "anthropic"
    assert response.message.provider_content[0] == {"type": "thinking", "thinking": "Let me think.", "signature": "sig"}
    assert len(response.message.provider_content) == 6


def test_text_resumes_as_a_new_paragraph_after_tool_blocks(provider, client):
    client.messages.create.return_value = message(
        text("Searching."), Block(type="server_tool_use", id="s", name="web_search", input={}), text("Found it."))
    assert provider.generate(module()).text == "Searching.\n\nFound it."


@pytest.mark.parametrize("stop_reason, expected", [
    ("end_turn", "stop"), ("stop_sequence", "stop"), ("max_tokens", "length"), ("pause_turn", "pause"),
])
def test_stop_reasons(provider, client, stop_reason, expected):
    client.messages.create.return_value = message(text("x"), stop_reason=stop_reason)
    assert provider.generate(module()).finish_reason == expected


def test_empty_refusal_becomes_content_filter_error(provider, client):
    client.messages.create.return_value = message(stop_reason="refusal")
    with pytest.raises(ContentFilterError):
        provider.generate(module())


def test_structured_output_is_parsed_by_the_base(provider, client):
    client.messages.create.return_value = message(text('{"value": "ok"}'))
    assert provider.generate(module(structure=Answer)).parsed == Answer(value="ok")
    assert "format" in sent(client)["output_config"]


def test_callable_tools_loop_replays_the_assistant_turn(provider, client):
    first = message(Block(type="thinking", thinking="", signature="s"), tool_use("get_weather", {"city": "Rome"}),
                    stop_reason="tool_use")
    client.messages.create.side_effect = [first, message(text("It is sunny."))]
    response = provider.generate(module(tools=[get_weather]))

    assert response.text == "It is sunny." and response.usage.input_tokens == 20
    follow_up = sent(client)["messages"]
    assert follow_up[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "s"}
    assert follow_up[2]["content"] == [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny in Rome"}]


def test_betas_route_to_beta_messages_and_timeout_uses_with_options(provider, client):
    client.beta.messages.create.return_value = message(text("beta"))
    assert provider.generate(module(provider_options={"betas": ["compact-2026-01-12"]})).text == "beta"
    assert sent(client.beta)["betas"] == ["compact-2026-01-12"]

    scoped = client.with_options.return_value
    scoped.messages.create.return_value = message(text("slow"))
    assert provider.generate(module(timeout=5.0)).text == "slow"
    client.with_options.assert_called_with(timeout=5.0)


class FakeStream:
    def __init__(self, events: list, final: object):
        self.events, self.final, self.closed = events, final, False

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *exc_info) -> None:
        self.closed = True

    def __iter__(self):
        return iter(self.events)

    def get_final_message(self) -> object:
        return self.final


def event(event_type: str, **fields) -> types.SimpleNamespace:
    return types.SimpleNamespace(type=event_type, **fields)


def delta(kind: str, **fields) -> types.SimpleNamespace:
    return event("content_block_delta", delta=types.SimpleNamespace(type=kind, **fields))


def test_stream_emits_deltas_tool_calls_usage_and_done(provider, client, recorded_usage):
    final = message(Block(type="thinking", thinking="hmm", signature="s"), text("Hello"),
                    tool_use("lookup", {"q": "x"}), stop_reason="tool_use", tokens=usage(12, 9))
    stream = FakeStream([
        event("message_start", message=types.SimpleNamespace(id="msg_1", usage=usage(12, 1))),
        event("content_block_start", content_block=types.SimpleNamespace(type="thinking")),
        delta("thinking_delta", thinking="hmm"),
        event("content_block_start", content_block=types.SimpleNamespace(type="text")),
        delta("text_delta", text="Hel"), delta("text_delta", text="lo"),
        event("content_block_start", content_block=types.SimpleNamespace(type="tool_use")),
        delta("input_json_delta", partial_json='{"q"'),
        event("message_delta", usage=types.SimpleNamespace(output_tokens=9)),
        event("message_stop"),
    ], final)
    client.messages.stream.return_value = stream

    events = list(provider.stream(module(tools=[{"type": "web_search_20260318", "name": "web_search"}])))
    kinds = [item.type for item in events]
    assert kinds[:4] == ["usage", "reasoning", "text", "text"]
    assert "tool_call" in kinds and kinds[-1] == "done"

    done = events[-1].response
    assert done.text == "Hello" and done.reasoning == "hmm" and done.finish_reason == "tool_calls"
    assert done.tool_calls[0].name == "lookup"
    assert done.message.provider_content[0]["signature"] == "s"
    assert done.usage.output_tokens == 9 and stream.closed
    assert client.messages.stream.call_args.kwargs["max_tokens"] == 64_000
    assert recorded_usage.call_args.args[2].output_tokens == 9
