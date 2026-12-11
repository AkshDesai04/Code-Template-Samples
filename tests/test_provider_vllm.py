"""Offline unit tests for vLLM request building, parsing and streaming."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from core.llm_models.schemas import MediaPart, Message, TextPart, ToolChoice, ToolDefinition
from core.modules.base import Base
from test_provider_vllm_support import chunk, client, completion, provider, run, secrets, sent, texts  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]


def test_config_defaults_and_overrides(secrets):
    from core.llm_models.providers.vllm.provider import VLLMProvider

    with patch("core.llm_models.providers.vllm.provider.build_client") as build:
        defaults = VLLMProvider(api_key=None, base=Base(model="m"))
        build.assert_called_with("vllm", "EMPTY", "http://localhost:8000/v1")
        secrets.update(VLLM_URL="http://gpu:9000/v1/", VLLM_KEY="k")
        custom = VLLMProvider(api_key=None, base=Base(model="m"))
        build.assert_called_with("vllm", "k", "http://gpu:9000/v1/")
    assert defaults.root == "http://localhost:8000" and custom.root == "http://gpu:9000"


def test_top_k_and_options_land_in_extra_body(provider, client):
    client.chat.completions.create.return_value = completion("ok")
    run(provider, top_k=40, provider_options={"min_p": 0.1, "guided_regex": "[0-9]+", "structured_outputs": {"choice": ["a"]}})
    assert sent(client)["extra_body"] == {
        "top_k": 40, "min_p": 0.1, "guided_regex": "[0-9]+", "structured_outputs": {"choice": ["a"]},
    }
    assert "reasoning_effort" not in sent(client)


@pytest.mark.parametrize("reasoning, enabled", [("none", False), (0, False), ("high", True), (2048, True)])
def test_reasoning_maps_to_enable_thinking(provider, client, reasoning, enabled):
    client.chat.completions.create.return_value = completion("ok")
    run(provider, reasoning_budget=reasoning)
    assert sent(client)["extra_body"]["chat_template_kwargs"] == {"enable_thinking": enabled}


def test_caller_template_kwargs_override_toggle(provider, client):
    client.chat.completions.create.return_value = completion("ok")
    run(provider, reasoning_budget="none", provider_options={"chat_template_kwargs": {"enable_thinking": True, "x": 1}})
    assert sent(client)["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True, "x": 1}


def test_structure_becomes_json_schema_and_parses(provider, client):
    class Answer(BaseModel):
        value: int

    client.chat.completions.create.return_value = completion('{"value": 4}')
    response = run(provider, structure=Answer)
    assert sent(client)["response_format"]["type"] == "json_schema"
    assert response.parsed == Answer(value=4)


def test_tools_and_named_choice(provider, client):
    client.chat.completions.create.return_value = completion("", tool_calls=[("add", '{"a": 1}')])
    response = run(provider, tools=[ToolDefinition(name="add")], tool_choice="required")
    assert sent(client)["tools"][0]["function"]["name"] == "add" and sent(client)["tool_choice"] == "required"
    assert response.tool_calls[0].arguments == {"a": 1} and response.finish_reason == "tool_calls"
    client.chat.completions.create.return_value = completion("ok")
    run(provider, tools=[ToolDefinition(name="add")], tool_choice=ToolChoice(mode="tool", name="add"))
    assert sent(client)["tool_choice"] == {"type": "function", "function": {"name": "add"}}


def test_image_video_audio_blocks(provider, client):
    client.chat.completions.create.return_value = completion("ok")
    parts = [
        TextPart(text="look"),
        MediaPart(type="image", mime_type="image/png", url="http://x/i.png"),
        MediaPart(type="video", mime_type="video/mp4", url="http://x/v.mp4"),
        MediaPart(type="audio", mime_type="audio/wav", data="QUJD"),
        MediaPart(type="audio", mime_type="audio/ogg", data="QUJD"),
    ]
    run(provider, messages=[Message(role="user", content=parts)], prompt=None)
    blocks = sent(client)["messages"][-1]["content"]
    assert [b["type"] for b in blocks] == ["text", "image_url", "video_url", "input_audio", "audio_url"]
    assert blocks[3]["input_audio"] == {"data": "QUJD", "format": "wav"}


def test_reasoning_content_and_inline_think_tags(provider, client):
    client.chat.completions.create.return_value = completion("<think>inline</think>answer", reasoning_content="native")
    response = run(provider)
    assert response.text == "answer" and response.reasoning == "native\ninline"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (3, 5)


def test_stream_splits_think_tags_across_chunks_and_reports_usage(provider, client):
    usage = SimpleNamespace(prompt_tokens=4, completion_tokens=6)
    client.chat.completions.create.return_value = iter([
        chunk(reasoning_content="server "), chunk("<thi"), chunk("nk>deep</think>hel"), chunk("lo", finish_reason="stop"),
        chunk(usage=usage),
    ])
    events = list(provider.stream(Base(prompt="hi", max_retries=1), model="m"))
    assert texts(events, "text") == "hello" and texts(events, "reasoning") == "server deep"
    assert events[-1].type == "done" and events[-1].response.usage.output_tokens == 6
    assert sent(client)["stream"] is True and sent(client)["stream_options"] == {"include_usage": True}
