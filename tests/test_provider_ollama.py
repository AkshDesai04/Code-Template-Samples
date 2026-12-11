"""Offline unit tests for request building in the Ollama provider."""

from unittest.mock import patch

import pytest
from pydantic import BaseModel

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.schemas import MediaPart, Message, TextPart, ToolCall, ToolDefinition, ToolResult
from core.modules.base import Base
from test_provider_ollama_support import chat_response, client, provider, secrets, sent  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]

PNG = b"\x89PNG\r\n\x1a\nxxxx"


class Answer(BaseModel):
    value: int


def run(provider, client, **module_fields):
    client.chat.return_value = chat_response("ok")
    return provider.generate(Base(prompt="hi", **module_fields), model="llama3")


def test_system_and_history_and_sampling(provider, client):
    history = [Message(role="user", content="a"), Message(role="assistant", content="b")]
    run(provider, client, system_prompt="be brief", messages=history, temperature=0.2, max_tokens=50,
        stop_sequences=["x"], seed=1, top_k=4, presence_penalty=0.1)
    args = sent(client)
    assert [m["role"] for m in args["messages"]] == ["system", "user", "assistant", "user"]
    assert args["options"] == {"temperature": 0.2, "num_predict": 50, "stop": ["x"], "seed": 1,
                               "top_k": 4, "presence_penalty": 0.1}
    assert "think" not in args and "tools" not in args and "format" not in args


def test_unset_options_are_omitted(provider, client):
    run(provider, client)
    assert "options" not in sent(client)


def test_options_split_between_runtime_and_chat_arguments(provider, client):
    run(provider, client, provider_options={"num_ctx": 4096, "min_p": 0.05, "keep_alive": "5m"})
    args = sent(client)
    assert args["options"] == {"num_ctx": 4096, "min_p": 0.05}
    assert args["keep_alive"] == "5m"


def test_tools_tool_calls_and_results_round_trip(provider, client):
    tool = ToolDefinition(name="add", description="adds", parameters={"type": "object", "properties": {}})
    messages = [
        Message(role="user", content="2+2"),
        Message(role="assistant", content=[ToolCall(id="c1", name="add", arguments={"a": 2})]),
        Message(role="tool", content=[ToolResult(tool_call_id="c1", content="4"),
                                      ToolResult(tool_call_id="zz", name="other", content="x")]),
    ]
    run(provider, client, tools=[tool], messages=messages)
    args = sent(client)
    assert args["tools"][0]["function"]["name"] == "add"
    assistant, first, second = args["messages"][1:4]
    assert assistant["tool_calls"] == [{"function": {"name": "add", "arguments": {"a": 2}}}]
    assert first == {"role": "tool", "content": "4", "tool_name": "add"}
    assert second["tool_name"] == "other"


def test_tool_choice_none_omits_tools(provider, client):
    tool = ToolDefinition(name="add")
    run(provider, client, tools=[tool], tool_choice="none")
    assert "tools" not in sent(client)


def test_native_tools_pass_through(provider, client):
    native = {"type": "function", "function": {"name": "web_search"}}
    run(provider, client, tools=[native])
    assert sent(client)["tools"] == [native]


def test_inline_image_is_sent_as_bytes(provider, client):
    client.chat.return_value = chat_response("ok")
    provider.generate(Base(prompt="look"), uploaded_file=[MediaPart.from_bytes(PNG, "image/png")], model="llama3")
    message = sent(client)["messages"][-1]
    assert message["images"] == [PNG]
    assert message["content"] == "look"


def test_pdf_falls_back_to_text(provider, client):
    pdf = MediaPart.from_bytes(b"%PDF", "application/pdf")
    client.chat.return_value = chat_response("ok")
    with patch("core.llm_models.utils.media_adapt.extract_text_from_pdf_bytes", return_value="PDF BODY"):
        provider.generate(Base(prompt="sum"), uploaded_file=[pdf], model="llama3")
    content = sent(client)["messages"][-1]["content"]
    assert "PDF BODY" in content and "images" not in sent(client)["messages"][-1]


@pytest.mark.parametrize("part", [
    MediaPart(type="image", url="http://169.254.169.254/x.png"),
    MediaPart(type="document", url="http://example.com/x.pdf"),
    MediaPart(type="image", file_id="file-1"),
])
def test_remote_media_is_rejected_without_fetching(provider, client, part):
    with pytest.raises(UnsupportedFeatureError):
        provider.generate(Base(prompt="x"), uploaded_file=[part], model="llama3")
    client.chat.assert_not_called()


def test_structure_becomes_json_schema_format(provider, client):
    client.chat.return_value = chat_response('{"value": 3}')
    response = provider.generate(Base(prompt="x", structure=Answer), model="llama3")
    assert sent(client)["format"] == Answer.model_json_schema()
    assert response.parsed == Answer(value=3)


def test_json_mime_type_uses_plain_json_format(provider, client):
    run(provider, client, response_mime_type="application/json")
    assert sent(client)["format"] == "json"


@pytest.mark.parametrize("reasoning, expected", [("high", "high"), ("minimal", "low"), ("none", False), (0, False), (2048, True)])
def test_reasoning_maps_to_think(provider, client, reasoning, expected):
    run(provider, client, reasoning_budget=reasoning)
    assert sent(client)["think"] == expected


def test_return_reasoning_enables_thinking(provider, client):
    run(provider, client, return_reasoning=True)
    assert sent(client)["think"] is True


def test_assistant_thinking_is_replayed(provider, client):
    first = chat_response("", thinking="plan", tool_calls=[("add", {"a": 1})])
    client.chat.return_value = first
    response = provider.generate(Base(prompt="x"), model="llama3")
    client.chat.return_value = chat_response("done")
    provider.generate(Base(prompt="y", messages=[Message(role="user", content="x"), response.message]), model="llama3")
    assert sent(client)["messages"][1]["thinking"] == "plan"


def test_logprobs_are_forwarded(provider, client):
    run(provider, client, logprobs=True, top_logprobs=2)
    assert sent(client)["logprobs"] is True and sent(client)["top_logprobs"] == 2
