"""
Offline tests for how AnthropicProvider converts conversations and media.
"""

import base64

import pytest

from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.schemas import MediaPart, Message, TextPart, ToolCall, ToolResult
from test_provider_anthropic_support import build

pytestmark = [pytest.mark.providers, pytest.mark.unit]

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 8
PDF = b"%PDF-1.7 fake"


def user_blocks(**settings) -> list:
    return build(**settings)["messages"][-1]["content"]


def test_media_goes_before_text_with_base64_url_and_file_sources():
    parts = [
        MediaPart.from_bytes(PNG, "image/png"),
        MediaPart(type="image", url="https://example.com/a.png"),
        MediaPart(type="document", mime_type="application/pdf", file_id="file_1", name="Report"),
    ]
    blocks = user_blocks(prompt="Describe", uploaded_file=parts, return_citations=False)
    assert blocks[0] == {"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": base64.b64encode(PNG).decode()}}
    assert blocks[1] == {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
    assert blocks[2] == {"type": "document", "source": {"type": "file", "file_id": "file_1"}, "title": "Report"}
    assert blocks[3] == {"type": "text", "text": "Describe"}


def test_pdf_is_a_native_document_with_citations_unless_structured():
    pdf = MediaPart.from_bytes(PDF, "application/pdf")
    block = user_blocks(uploaded_file=[pdf])[0]
    assert block["source"]["type"] == "base64" and block["source"]["media_type"] == "application/pdf"
    assert block["citations"] == {"enabled": True}
    assert "citations" not in user_blocks(uploaded_file=[pdf], structure={"type": "object"})[0]


def test_text_document_is_sent_as_plain_text_source():
    block = user_blocks(uploaded_file=[MediaPart.from_bytes(b"col\n1", "text/csv")], return_citations=False)[0]
    assert block == {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "col\n1"}}


def test_unreadable_media_is_rejected_before_sending():
    docx = MediaPart.from_bytes(b"PK..", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    with pytest.raises(UnsupportedFeatureError):
        build(uploaded_file=[docx])
    with pytest.raises(UnsupportedFeatureError):
        build(uploaded_file=[MediaPart.from_bytes(b"ID3", "audio/mpeg")])


def test_tool_calls_and_results_round_trip():
    history = [
        Message(role="user", content="Weather in Paris and Rome?"),
        Message(role="assistant", content=[
            TextPart(text="Checking."),
            ToolCall(id="t1", name="get_weather", arguments={"city": "Paris"}),
            ToolCall(id="t2", name="get_weather", arguments={"city": "Rome"}),
        ]),
        Message(role="tool", content=[ToolResult(tool_call_id="t1", content="sunny")]),
        Message(role="tool", content=[ToolResult(tool_call_id="t2", content="boom", is_error=True)]),
    ]
    messages = build(prompt=None, messages=history)["messages"]
    assert [entry["role"] for entry in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == [
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Paris"}},
        {"type": "tool_use", "id": "t2", "name": "get_weather", "input": {"city": "Rome"}},
    ]
    assert messages[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "sunny"},
        {"type": "tool_result", "tool_use_id": "t2", "content": "boom", "is_error": True},
    ]


def test_tool_result_with_media_content():
    result = ToolResult(tool_call_id="t1", content=[TextPart(text="chart"), MediaPart.from_bytes(PNG, "image/png")])
    history = [Message(role="tool", content=[result])]
    content = build(prompt=None, messages=history)["messages"][0]["content"][0]["content"]
    assert content[0] == {"type": "text", "text": "chart"} and content[1]["type"] == "image"


def test_own_assistant_turns_are_replayed_verbatim():
    native = [
        {"type": "thinking", "thinking": "", "signature": "sig=="},
        {"type": "tool_use", "id": "t1", "name": "f", "input": {}},
    ]
    history = [
        Message(role="user", content="Go"),
        Message(role="assistant", content=[ToolCall(id="t1", name="f")], provider="anthropic", provider_content=native),
        Message(role="tool", content=[ToolResult(tool_call_id="t1", content="ok")]),
    ]
    assert build(prompt=None, messages=history)["messages"][1]["content"] == native


def test_other_providers_turns_are_rebuilt_from_neutral_content():
    history = [
        Message(role="user", content="Hi"),
        Message(role="assistant", content="Hello", provider="openai", provider_content=[{"type": "reasoning"}]),
    ]
    assert build(messages=history)["messages"][1]["content"] == [{"type": "text", "text": "Hello"}]


def test_system_messages_are_hoisted():
    history = [Message(role="system", content="Rules."), Message(role="user", content="Hi")]
    kwargs = build(prompt=None, messages=history)
    assert kwargs["system"] == "Rules." and kwargs["messages"][0]["role"] == "user"
