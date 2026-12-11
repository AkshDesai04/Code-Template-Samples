"""
Offline unit tests for GenerationRequest -> Gemini contents and config.
"""

from unittest.mock import MagicMock

import pytest
from google.genai import types
from pydantic import BaseModel

from core.llm_models.errors import InvalidRequestError
from core.llm_models.providers.gemini.request_builder import build_config, build_request
from core.llm_models.schemas import (
    GenerationRequest, MediaPart, Message, TextPart, ToolCall, ToolChoice, ToolDefinition, ToolResult,
)

pytestmark = [pytest.mark.providers, pytest.mark.unit]


def _request(**fields) -> GenerationRequest:
    fields.setdefault("messages", [Message(role="user", content="hi")])
    return GenerationRequest(model="gemini/gemini-2.5-flash", **fields)


def test_unset_fields_are_not_sent_and_prefix_is_stripped():
    built = build_request(_request(), MagicMock(), vertex=False)
    assert built["model"] == "gemini-2.5-flash"
    sent = built["config"].model_dump(exclude_none=True)
    assert set(sent) == {"automatic_function_calling"}
    assert built["config"].automatic_function_calling.disable is True


def test_sampling_and_system_fields_map_onto_config():
    config = build_config(_request(
        system="Be brief.", temperature=0.3, top_p=0.9, top_k=20, max_tokens=64, stop=["END"], seed=1,
        presence_penalty=0.1, frequency_penalty=0.2, logprobs=True, top_logprobs=3, candidate_count=2,
        safety_settings=[types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE")],
        cached_content="cachedContents/abc", service_tier="flex", timeout=2.5,
    ), vertex=False)
    assert config.system_instruction == "Be brief." and config.max_output_tokens == 64
    assert (config.temperature, config.top_p, config.top_k, config.seed) == (0.3, 0.9, 20, 1)
    assert config.stop_sequences == ["END"] and config.candidate_count == 2
    assert config.response_logprobs is True and config.logprobs == 3
    assert config.cached_content == "cachedContents/abc" and config.service_tier == "flex"
    assert config.http_options.timeout == 2500 and len(config.safety_settings) == 1


def test_single_candidate_and_labels_only_where_valid():
    assert build_config(_request(candidate_count=1, metadata={"team": "a"}), vertex=False).candidate_count is None
    assert build_config(_request(metadata={"team": "a"}), vertex=False).labels is None
    assert build_config(_request(metadata={"team": "a"}), vertex=True).labels == {"team": "a"}


def test_options_are_merged_last():
    config = build_config(_request(temperature=0.1, options={"temperature": 0.9, "response_modalities": ["TEXT"]}),
                          vertex=False)
    assert config.temperature == 0.9 and config.response_modalities == ["TEXT"]


def test_structure_uses_json_schema():
    class Person(BaseModel):
        name: str

    config = build_config(_request(structure=Person), vertex=False)
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema["properties"]["name"]["type"] == "string"
    raw = build_config(_request(structure={"type": "object"}), vertex=False)
    assert raw.response_json_schema == {"type": "object"}
    plain = build_config(_request(response_mime_type="application/json"), vertex=False)
    assert plain.response_mime_type == "application/json" and plain.response_json_schema is None


@pytest.mark.parametrize("reasoning, field, expected", [
    ("high", "thinking_level", "HIGH"), ("max", "thinking_level", "HIGH"), ("none", "thinking_level", "MINIMAL"),
    ("medium", "thinking_level", "MEDIUM"), (0, "thinking_budget", 0), (-1, "thinking_budget", -1),
])
def test_reasoning_maps_onto_thinking_config(reasoning, field, expected):
    thinking = build_config(_request(reasoning=reasoning), vertex=False).thinking_config
    assert getattr(thinking, field) == expected and thinking.include_thoughts is None


def test_return_reasoning_requests_thoughts_and_bad_effort_fails():
    assert build_config(_request(return_reasoning=True), vertex=False).thinking_config.include_thoughts is True
    with pytest.raises(InvalidRequestError):
        build_config(_request(reasoning="extreme"), vertex=False)


def test_tools_native_tools_and_tool_choice():
    config = build_config(_request(
        tools=[ToolDefinition(name="lookup", description="Find", parameters={"type": "object", "properties": {}})],
        native_tools=[{"google_search": {}}, types.Tool(code_execution=types.ToolCodeExecution())],
        tool_choice=ToolChoice(mode="tool", name="lookup"),
    ), vertex=False)
    declaration = config.tools[0].function_declarations[0]
    assert declaration.name == "lookup" and declaration.parameters_json_schema == {"type": "object", "properties": {}}
    assert config.tools[1].google_search is not None and config.tools[2].code_execution is not None
    calling = config.tool_config.function_calling_config
    assert calling.mode == "ANY" and calling.allowed_function_names == ["lookup"]
    assert build_config(_request(tool_choice=ToolChoice(mode="none")), vertex=False) \
        .tool_config.function_calling_config.mode == "NONE"


def test_history_tool_calls_and_results():
    messages = [
        Message(role="user", content="Weather?"),
        Message(role="assistant", content=[TextPart(text="Checking."),
                                           ToolCall(id="srv-1", name="weather", arguments={"city": "Rome"}),
                                           ToolCall(id="gemini-call-abc", name="time", arguments={})]),
        Message(role="tool", content=[ToolResult(tool_call_id="srv-1", content="Sunny"),
                                      ToolResult(tool_call_id="gemini-call-abc", name="time", content="noon",
                                                 is_error=True)]),
    ]
    contents = build_request(_request(messages=messages), MagicMock(), vertex=False)["contents"]
    assert [content.role for content in contents] == ["user", "model", "user"]
    calls = contents[1].parts
    assert calls[0].text == "Checking." and calls[1].function_call.id == "srv-1" and calls[2].function_call.id is None
    first, second = (part.function_response for part in contents[2].parts)
    assert (first.name, first.id, first.response) == ("weather", "srv-1", {"output": "Sunny"})
    assert (second.name, second.id, second.response) == ("time", None, {"error": "noon"})


def test_replay_uses_provider_content_verbatim():
    native = {"role": "model", "parts": [{"text": "x", "thought_signature": "c2ln"}]}
    message = Message(role="assistant", content="ignored", provider="google", provider_content=native)
    contents = build_request(_request(messages=[Message(role="user", content="q"), message]), None, False)["contents"]
    assert contents[1].parts[0].text == "x" and contents[1].parts[0].thought_signature == b"sig"


def test_media_sources():
    client = MagicMock()
    client.files.get.return_value = types.File(name="files/abc", uri="https://files/abc", mime_type="video/mp4")
    parts = [
        MediaPart.from_bytes(b"%PDF", "application/pdf"),
        MediaPart(type="image", url="gs://bucket/cat.png", mime_type="image/png"),
        MediaPart(type="video", file_id="files/abc"),
        MediaPart(type="audio", file_id="https://generativelanguage/files/xyz", mime_type="audio/mp3"),
        MediaPart(type="image", native=types.Part(text="native")),
        MediaPart(type="video", native=types.File(uri="https://files/v", mime_type="video/mp4")),
    ]
    sent = build_request(_request(messages=[Message(role="user", content=parts)]), client, False)["contents"][0].parts
    assert sent[0].inline_data.data == b"%PDF" and sent[0].inline_data.mime_type == "application/pdf"
    assert sent[1].file_data.file_uri == "gs://bucket/cat.png"
    assert (sent[2].file_data.file_uri, sent[2].file_data.mime_type) == ("https://files/abc", "video/mp4")
    assert sent[3].file_data.file_uri == "https://generativelanguage/files/xyz"
    assert sent[4].text == "native" and sent[5].file_data.file_uri == "https://files/v"
    client.files.get.assert_called_once_with(name="files/abc")
