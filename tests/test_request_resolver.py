"""
Unit tests for request resolution (core.llm_models.request_resolver) and
attachment normalisation (core.llm_models.attachments).
"""

import pytest
from pydantic import BaseModel

from core.llm_models.attachments import coerce_attachments, sniff_image_mime
from core.llm_models.errors import InvalidRequestError
from core.llm_models.request_resolver import resolve_request
from core.llm_models.schemas import MediaPart, Message, TextPart, ToolCall, ToolChoice, ToolDefinition
from core.modules.base import Base

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
pytestmark = [pytest.mark.llm, pytest.mark.unit]


class Answer(BaseModel):
    value: int


def lookup(city: str, units: str = "metric") -> str:
    """Look up the weather."""
    return f"{city}:{units}"


def test_kwargs_override_module_which_overrides_defaults():
    defaults = Base(model="m", temperature=0.1, top_p=0.5, max_tokens=10)
    module = Base(prompt="hi", model="m", temperature=0.2, top_p=0.6)
    request = resolve_request(module, defaults=defaults, temperature=0.9)

    assert request.temperature == 0.9      # kwargs
    assert request.top_p == 0.6            # module
    assert request.max_tokens == 10        # provider defaults


def test_unset_sampling_stays_unset():
    request = resolve_request(Base(prompt="hi", model="m"))
    assert request.temperature is None and request.top_p is None and request.top_k is None
    assert request.response_mime_type is None and not request.wants_json


def test_kwarg_aliases_are_accepted():
    module = Base(prompt="hi", model="m")
    request = resolve_request(module, schema=Answer, stop="END", reasoning_effort="high", max_retries=5)

    assert request.structure is Answer
    assert request.stop == ["END"]
    assert request.reasoning == "high"
    assert request.max_attempts == 5


def test_pydantic_schema_attribute_is_not_mistaken_for_a_structure():
    """BaseModel has a ``schema`` method; only the kwarg alias may be read."""
    assert resolve_request(Base(prompt="hi", model="m")).structure is None


def test_system_messages_are_hoisted_and_prompt_appended():
    module = Base(
        prompt="and now?", model="m", system_prompt="Be brief.",
        messages=[
            Message(role="system", content="Use metric."),
            Message(role="user", content="first"),
            Message(role="assistant", content="reply"),
        ],
    )
    request = resolve_request(module)

    assert request.system == "Be brief.\n\nUse metric."
    assert [message.role for message in request.messages] == ["user", "assistant", "user"]
    assert request.messages[-1].text == "and now?"


def test_attachments_join_the_final_user_turn_media_first():
    request = resolve_request(Base(prompt="describe", model="m"), [PNG_BYTES, "extracted text"])
    parts = request.messages[-1].parts

    assert isinstance(parts[0], MediaPart) and parts[0].mime_type == "image/png"
    assert isinstance(parts[1], TextPart)
    assert parts[1].text.startswith("describe") and "extracted text" in parts[1].text


def test_empty_request_is_rejected():
    with pytest.raises(InvalidRequestError):
        resolve_request(Base(model="m"))
    with pytest.raises(InvalidRequestError, match="No model"):
        resolve_request(Base(prompt="hi", models=[]))


def test_tools_are_sorted_into_definitions_handlers_and_native():
    native = {"type": "web_search"}
    declared = ToolDefinition(name="declared", parameters={"type": "object", "properties": {}})
    request = resolve_request(Base(prompt="hi", model="m", tools=[lookup, declared, Answer, native], tool_choice="lookup"))

    assert [tool.name for tool in request.tools] == ["lookup", "declared", "Answer"]
    assert request.tools[0].parameters["required"] == ["city"]
    assert request.tools[0].description == "Look up the weather."
    assert list(request.tool_handlers) == ["lookup"]
    assert request.native_tools == [native]
    assert request.tool_choice == ToolChoice(mode="tool", name="lookup")


def test_provider_options_merge_in_precedence_order():
    defaults = Base(model="m", provider_options={"a": 1, "b": 1})
    module = Base(prompt="hi", model="m", provider_options={"b": 2, "c": 2})
    request = resolve_request(module, defaults=defaults, provider_options={"c": 3})
    assert request.options == {"a": 1, "b": 2, "c": 3}


def test_coerce_attachments_accepts_legacy_shapes():
    data_url = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
    remote = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    native = object()
    parts = coerce_attachments([[data_url, remote], "text", native, None])

    assert parts[0].mime_type == "image/jpeg" and parts[0].data == "AAAA"
    assert parts[1].url == "https://example.com/a.png"
    assert isinstance(parts[2], TextPart)
    assert parts[3].native is native
    assert len(parts) == 4


def test_media_part_requires_exactly_one_source():
    with pytest.raises(ValueError):
        MediaPart(type="image")
    with pytest.raises(ValueError):
        MediaPart(type="image", data="AAAA", url="https://example.com/a.png")
    assert MediaPart.from_bytes(PNG_BYTES, "image/png").to_bytes() == PNG_BYTES


def test_sniff_image_mime():
    assert sniff_image_mime(PNG_BYTES) == "image/png"
    assert sniff_image_mime(b"\xff\xd8\xff\xe0") == "image/jpeg"
    assert sniff_image_mime(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"


def test_message_helpers():
    message = Message(role="assistant", content=[TextPart(text="a"), ToolCall(id="1", name="t")])
    assert message.text == "a" and message.tool_calls[0].name == "t"
    replayable = Message(role="assistant", content="a", provider="openai", provider_content=[{"x": 1}])
    assert replayable.replay_for("openai") == [{"x": 1}]
    assert replayable.replay_for("anthropic") is None
