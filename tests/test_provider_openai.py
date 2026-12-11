"""Offline unit tests for API selection, Chat Completions and errors in the OpenAI provider."""

import httpx
import openai
import pytest
from pydantic import BaseModel

from core.llm_models.errors import (
    ContentFilterError, InvalidRequestError, ModelNotFoundError, RateLimitError, StructuredOutputError,
)
from core.llm_models.providers.openai.model_rules import adapt_request, is_reasoning_model, select_api
from core.llm_models.schemas import GenerationRequest, Message, ToolDefinition
from core.modules.base import Base
from test_provider_openai_support import (  # noqa: F401
    api_type, chat_sent, client, completion, event, provider, response, responses_sent, run, text_item,
)

pytestmark = [pytest.mark.providers, pytest.mark.unit]

WEB_SEARCH = {"type": "web_search"}


class Answer(BaseModel):
    value: int


def request(model: str = "gpt-4o", **fields) -> GenerationRequest:
    return GenerationRequest(model=model, messages=[Message(role="user", content="hi")], **fields)


def status_error(status: int, message: str, code: str = None) -> openai.APIStatusError:
    raw = httpx.Response(status, request=httpx.Request("POST", "https://api.openai.com/v1/x"),
                         headers={"retry-after": "2"})
    error_type = {400: openai.BadRequestError, 404: openai.NotFoundError, 429: openai.RateLimitError}[status]
    return error_type(message, response=raw, body={"message": message, "code": code})


@pytest.mark.parametrize("model, expected", [
    ("o3-mini", True), ("gpt-5.2", True), ("openai/o1", True), ("gpt-5-chat-latest", False), ("gpt-4o", False),
])
def test_reasoning_model_detection(model, expected):
    assert is_reasoning_model(model) is expected


def test_api_option_wins_then_pricing_table_then_default(api_type):
    assert select_api(request(options={"api": "responses"})) == "responses"
    api_type.return_value = "responses"
    assert select_api(request()) == "responses"
    api_type.return_value = None
    assert select_api(request()) == "chat_completions"
    assert select_api(request(native_tools=[WEB_SEARCH])) == "responses"
    assert select_api(request(model="gpt-9-pro")) == "responses"


def test_invalid_api_option_is_rejected():
    with pytest.raises(InvalidRequestError):
        select_api(request(options={"api": "completions"}))


def test_pricing_table_marks_pro_models_as_responses():
    assert select_api(request(model="gpt-5-pro")) == "responses"


def test_adapt_request_strips_prefix_option_and_unsupported_fields():
    adapted = adapt_request(request(model="openai/o3", temperature=0.3, top_p=0.9, logprobs=True,
                                    reasoning="high", options={"api": "responses", "store": False}))
    assert (adapted.model, adapted.temperature, adapted.top_p, adapted.logprobs) == ("o3", None, None, None)
    assert adapted.reasoning == "high" and adapted.options == {"store": False}
    assert adapt_request(request(reasoning="high", temperature=0.3)).reasoning is None


def test_chat_request_for_non_reasoning_model(provider, client):
    client.chat.completions.create.return_value = completion("hello")
    result = run(provider, temperature=0.2, max_tokens=50, seed=3, reasoning_budget="high", system_prompt="sys")
    sent = chat_sent(client)
    assert sent["model"] == "gpt-4o" and sent["temperature"] == 0.2 and sent["seed"] == 3
    assert sent["max_completion_tokens"] == 50 and "max_tokens" not in sent
    assert "reasoning_effort" not in sent
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert result.text == "hello" and result.usage.input_tokens == 4 and result.usage.cached_tokens == 6


def test_chat_request_for_reasoning_model(provider, client):
    client.chat.completions.create.return_value = completion("hello", model="o3")
    run(provider, model="o3", temperature=0.2, top_p=0.5, presence_penalty=0.1, reasoning_budget="low",
        max_tokens=10, provider_options={"api": "chat_completions"})
    sent = chat_sent(client)
    assert sent["reasoning_effort"] == "low" and sent["max_completion_tokens"] == 10
    assert not {"temperature", "top_p", "presence_penalty", "api"} & set(sent)
    assert "extra_body" not in sent


def test_pydantic_structure_uses_the_sdk_parse_helper(provider, client):
    parsed = client.chat.completions.parse.return_value = completion('{"value": 4}')
    parsed.choices[0].message.parsed = Answer(value=4)
    result = run(provider, structure=Answer)
    assert client.chat.completions.parse.call_args.kwargs["response_format"] is Answer
    assert result.parsed == Answer(value=4)
    client.chat.completions.create.assert_not_called()


def test_parse_helper_is_skipped_for_non_strict_tools(provider, client):
    client.chat.completions.create.return_value = completion('{"value": 4}')
    tool = ToolDefinition(name="lookup", parameters={"type": "object", "properties": {}})
    result = run(provider, structure=Answer, tools=[tool])
    response_format = chat_sent(client)["response_format"]
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["additionalProperties"] is False
    assert result.parsed == Answer(value=4)


def test_open_schema_dict_is_sent_non_strict(provider, client):
    client.chat.completions.create.return_value = completion('{"a": 1}')
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    assert run(provider, structure=schema).parsed == {"a": 1}
    assert chat_sent(client)["response_format"]["json_schema"] == {"name": "response", "schema": schema, "strict": False}


def test_json_mime_type_requests_json_object(provider, client):
    client.chat.completions.create.return_value = completion('{"a": 1}')
    run(provider, response_mime_type="application/json")
    assert chat_sent(client)["response_format"] == {"type": "json_object"}


def test_not_a_chat_model_falls_back_to_responses(provider, client, api_type):
    api_type.return_value = "chat_completions"
    client.chat.completions.create.side_effect = status_error(404, "This is not a chat model and thus not supported")
    client.responses.create.return_value = response(text_item("from responses"))
    assert run(provider, model="o1-pro").text == "from responses"
    assert responses_sent(client)["model"] == "o1-pro"


def test_other_chat_errors_do_not_fall_back(provider, client):
    client.chat.completions.create.side_effect = status_error(400, "bad temperature")
    with pytest.raises(InvalidRequestError):
        run(provider)
    client.responses.create.assert_not_called()


def test_chat_stream_falls_back_to_responses(provider, client, api_type):
    client.chat.completions.create.side_effect = status_error(400, "Model only supported in v1/responses")
    final = response(text_item("hey"))
    client.responses.create.return_value = iter([
        event("response.output_text.delta", delta="hey", item_id="m", output_index=0, content_index=0, logprobs=[]),
        event("response.completed", response=final.model_dump()),
    ])
    events = list(provider.stream(Base(prompt="hi"), model="gpt-4o"))
    assert events[-1].response.text == "hey" and responses_sent(client)["stream"] is True


@pytest.mark.parametrize("error, expected", [
    (status_error(429, "slow down"), RateLimitError),
    (status_error(404, "no such model"), ModelNotFoundError),
    (status_error(400, "flagged", code="content_policy_violation"), ContentFilterError),
    (openai.ContentFilterFinishReasonError(), ContentFilterError),
])
def test_error_translation(provider, error, expected):
    translated = provider.translate_error(error)
    assert isinstance(translated, expected) and translated.provider == "openai"


def test_length_error_from_parse_helper_is_a_structured_output_error(provider):
    error = openai.LengthFinishReasonError(completion=completion("{", finish_reason="length"))
    assert isinstance(provider.translate_error(error), StructuredOutputError)


def test_rate_limit_keeps_retry_after(provider):
    assert provider.translate_error(status_error(429, "slow down")).retry_after == 2.0
