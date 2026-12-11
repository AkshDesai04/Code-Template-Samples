"""
``/v1/chat`` and ``/v1/chat/upload``: the happy path, request mapping, and
every field a client must not be able to set.
"""

import base64

import pytest

from core.llm_models.schemas import LLMResponse, MediaPart, Message, ToolCall
from tests.test_api_helpers import AUTH, make_client, make_settings

pytestmark = [pytest.mark.api, pytest.mark.unit]

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()


def _post(client, body):
    return client.post("/v1/chat", headers=AUTH, json=body)


def test_chat_happy_path_returns_serialised_response():
    client, fake = make_client()
    message = Message(role="assistant", content="hello", provider="openai", provider_content={"id": "r1"})
    fake.response = LLMResponse(text="hello", model="gpt-4o-mini", provider="openai", message=message, raw=object())
    response = _post(client, {"prompt": "hi", "system_prompt": "be brief", "temperature": 0.2})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "hello" and body["finish_reason"] == "stop"
    assert body["message"]["provider_content"] == {"id": "r1"}
    assert "raw" not in body
    module = fake.modules[0]
    assert (module.prompt, module.system_prompt, module.temperature) == ("hi", "be brief", 0.2)
    assert module.model == "openai/gpt-4o-mini"  # DEFAULT_MODEL


def test_tool_calls_are_returned_not_executed():
    client, fake = make_client()
    call = ToolCall(id="c1", name="get_weather", arguments={"city": "Pune"})
    fake.response = LLMResponse(tool_calls=[call], finish_reason="tool_calls")
    tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    body = _post(client, {"prompt": "weather?", "tools": tools, "tool_choice": "required"}).json()
    assert body["tool_calls"][0]["arguments"] == {"city": "Pune"}
    module = fake.modules[0]
    assert module.tools[0].name == "get_weather" and module.tool_choice.mode == "required"


def test_conversation_with_tool_results_and_response_format():
    client, fake = make_client()
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": [{"type": "tool_call", "id": "c1", "name": "get_weather"}], "provider": "openai"},
        {"role": "user", "content": [{"type": "tool_result", "tool_call_id": "c1", "content": "sunny"}]},
    ]
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    assert _post(client, {"messages": messages, "response_format": schema, "reasoning": "low"}).status_code == 200
    module = fake.modules[0]
    assert module.structure == schema and module.reasoning_budget == "low"
    assert module.messages[2].tool_results[0].content == "sunny"


@pytest.mark.parametrize("field", ["prompt_path", "timeout", "max_retries", "api_key", "base_url"])
def test_forbidden_fields_are_rejected_without_echoing_input(field):
    client, fake = make_client()
    response = _post(client, {"prompt": "hi", field: "SENTINEL-VALUE-/etc/passwd"})
    assert response.status_code == 422
    assert "SENTINEL" not in response.text
    assert response.json()["error"]["type"] == "validation_error"
    assert fake.modules == []


def test_media_native_field_cannot_arrive_over_the_wire():
    client, _ = make_client()
    part = {"type": "image", "mime_type": "image/png", "data": PNG, "native": {"x": 1}}
    assert _post(client, {"messages": [{"role": "user", "content": [part]}]}).status_code == 422


def test_provider_options_disabled_by_default():
    client, _ = make_client()
    response = _post(client, {"prompt": "hi", "provider_options": {"store": False}})
    assert response.status_code == 403 and response.json()["error"]["type"] == "feature_disabled"


@pytest.mark.parametrize("options", [
    {"extra_headers": {"x": "1"}}, {"BASE_URL": "http://x"}, {"api_key": "k"}, {"timeout": 900},
    {"nested": {"http_client": None}}, {"x_proxy_url": "http://y"},
])
def test_provider_options_deny_list_always_applies(options):
    client, _ = make_client(make_settings(allow_provider_options=True))
    assert _post(client, {"prompt": "hi", "provider_options": options}).status_code == 400


def test_provider_options_pass_when_enabled_and_safe():
    client, fake = make_client(make_settings(allow_provider_options=True))
    assert _post(client, {"prompt": "hi", "provider_options": {"logprobs": True}}).status_code == 200
    assert fake.modules[0].provider_options == {"logprobs": True}


def test_native_tools_disabled_by_default_and_url_checked_when_enabled():
    tool = {"type": "web_search"}
    client, _ = make_client()
    assert _post(client, {"prompt": "hi", "native_tools": [tool]}).status_code == 403
    enabled, fake = make_client(make_settings(allow_native_tools=True))
    assert _post(enabled, {"prompt": "hi", "native_tools": [tool]}).status_code == 200
    assert tool in fake.modules[0].tools
    mcp = {"type": "mcp", "server_url": "http://169.254.169.254/latest"}
    assert _post(enabled, {"prompt": "hi", "native_tools": [mcp]}).status_code == 400


def _image_url_message(url):
    return {"messages": [{"role": "user", "content": [{"type": "image", "url": url}]}]}


def test_remote_media_urls_are_off_by_default():
    client, _ = make_client()
    assert _post(client, _image_url_message("https://example.com/cat.png")).status_code == 403


@pytest.mark.parametrize("url", [
    "http://example.com/cat.png", "https://127.0.0.1/x", "https://localhost/x", "https://10.0.0.5/x",
    "https://[::1]/x", "https://169.254.169.254/latest", "https://2130706433/x", "https://user:pw@example.com/x",
    "file:///etc/passwd", "https://metadata.internal/x",
])
def test_unsafe_media_urls_are_rejected_even_when_enabled(url):
    client, _ = make_client(make_settings(allow_remote_media_urls=True))
    assert _post(client, _image_url_message(url)).status_code == 422


def test_public_https_media_url_is_accepted_when_enabled():
    client, fake = make_client(make_settings(allow_remote_media_urls=True))
    assert _post(client, _image_url_message("https://example.com/cat.png")).status_code == 200
    assert fake.modules[0].messages[0].media[0].url == "https://example.com/cat.png"


def test_provider_content_urls_must_be_public_https():
    client, _ = make_client()
    message = {"role": "assistant", "content": "x", "provider": "google",
               "provider_content": {"parts": [{"file_data": {"file_uri": "http://192.168.1.1/f"}}]}}
    assert _post(client, {"messages": [message, {"role": "user", "content": "more"}]}).status_code == 422


def test_invalid_base64_media_is_rejected():
    client, _ = make_client()
    part = {"type": "image", "mime_type": "image/png", "data": "not base64!!"}
    assert _post(client, {"messages": [{"role": "user", "content": [part]}]}).status_code == 422


def test_upload_attaches_files_to_the_final_user_turn():
    client, fake = make_client()
    files = [("files", ("../../cat.png", b"\x89PNGdata", "image/png"))]
    response = client.post("/v1/chat/upload", headers=AUTH, data={"request": '{"prompt": "describe"}'}, files=files)
    assert response.status_code == 200
    final = fake.modules[0].messages[-1]
    assert final.role == "user" and final.text == "describe" and fake.modules[0].prompt is None
    media: MediaPart = final.media[0]
    assert media.to_bytes() == b"\x89PNGdata" and media.name == "cat.png"


def test_upload_with_invalid_request_json_is_a_validation_error():
    client, _ = make_client()
    files = [("files", ("cat.png", b"data", "image/png"))]
    response = client.post("/v1/chat/upload", headers=AUTH, data={"request": '{"prompt_path": "/etc"}'}, files=files)
    assert response.status_code == 422
    assert "/etc" not in response.text
