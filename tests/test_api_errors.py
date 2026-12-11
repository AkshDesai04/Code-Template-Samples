"""
The error envelope: how each LLMError class, unexpected exceptions,
validation errors and unknown routes reach the client.
"""

import pytest

from core.llm_models.errors import (
    AllModelsFailedError, AuthenticationError, ContentFilterError, EmptyResponseError, InvalidRequestError,
    ModelNotFoundError, PermissionDeniedError, ProviderTimeoutError, ProviderUnavailableError, RateLimitError,
    RequestTooLargeError, StructuredOutputError, UnsupportedFeatureError,
)
from tests.test_api_helpers import AUTH, make_client

pytestmark = [pytest.mark.api, pytest.mark.unit]

DETAIL = "detail-from-provider"


def _chat_failing_with(error: Exception):
    client, fake = make_client()
    fake.response = error
    return client.post("/v1/chat", headers=AUTH, json={"prompt": "hi"})


@pytest.mark.parametrize("error_class,status,error_type", [
    (InvalidRequestError, 400, "invalid_request"),
    (UnsupportedFeatureError, 501, "unsupported_feature"),
    (ContentFilterError, 422, "content_filter"),
    (ModelNotFoundError, 404, "model_not_found"),
    (RequestTooLargeError, 413, "request_too_large"),
])
def test_client_fault_errors_pass_their_message_through(error_class, status, error_type):
    response = _chat_failing_with(error_class(DETAIL, provider="openai"))
    assert response.status_code == status
    error = response.json()["error"]
    assert (error["type"], error["message"], error["provider"]) == (error_type, DETAIL, "openai")
    assert error["request_id"] == response.headers["x-request-id"]


@pytest.mark.parametrize("error_class,status,error_type", [
    (AuthenticationError, 502, "upstream_error"),
    (PermissionDeniedError, 502, "upstream_error"),
    (ProviderUnavailableError, 502, "upstream_error"),
    (EmptyResponseError, 502, "upstream_error"),
    (StructuredOutputError, 502, "upstream_error"),
    (ProviderTimeoutError, 504, "upstream_timeout"),
    (RateLimitError, 429, "rate_limited"),
])
def test_server_side_errors_hide_their_message(error_class, status, error_type):
    response = _chat_failing_with(error_class(DETAIL, provider="anthropic"))
    assert response.status_code == status
    assert response.json()["error"]["type"] == error_type
    assert DETAIL not in response.text
    assert "credential" not in response.text.lower() and "auth" not in response.json()["error"]["message"].lower()


def test_provider_rate_limit_propagates_retry_after():
    response = _chat_failing_with(RateLimitError(DETAIL, provider="openai", retry_after=7.2))
    assert response.headers["retry-after"] == "8"


def test_fallback_chain_failure_is_classified_by_the_last_error():
    try:
        raise AllModelsFailedError("chain [...] failed: secret") from InvalidRequestError(DETAIL, provider="google")
    except AllModelsFailedError as wrapped:
        response = _chat_failing_with(wrapped)
    assert response.status_code == 400
    assert response.json()["error"]["message"] == DETAIL
    assert "secret" not in response.text


def test_unexpected_exception_is_generic_with_headers_and_id():
    response = _chat_failing_with(RuntimeError("password=hunter2 at C:/srv/app.py"))
    assert response.status_code == 500
    error = response.json()["error"]
    assert error == {"type": "internal_error", "message": "An internal error occurred.",
                     "request_id": response.headers["x-request-id"]}
    assert response.headers["x-content-type-options"] == "nosniff"


def test_validation_errors_do_not_echo_input_values():
    client, _ = make_client()
    response = client.post("/v1/chat", headers=AUTH, json={"prompt": "hi", "temperature": "SENTINEL-TEMP"})
    assert response.status_code == 422
    assert "SENTINEL" not in response.text
    details = response.json()["error"]["details"]
    assert details[0]["loc"][:2] == ["body", "temperature"]
    assert set(details[0]) == {"loc", "msg", "type"}


def test_malformed_json_is_a_validation_error():
    client, _ = make_client()
    headers = {**AUTH, "Content-Type": "application/json"}
    response = client.post("/v1/chat", headers=headers, content=b'{"prompt": "SENTINEL')
    assert response.status_code == 422 and "SENTINEL" not in response.text


def test_unknown_route_and_method_use_the_envelope():
    client, _ = make_client()
    assert client.get("/v1/nope", headers=AUTH).json()["error"]["type"] == "not_found"
    assert client.get("/v1/chat", headers=AUTH).json()["error"]["type"] == "method_not_allowed"


@pytest.mark.parametrize("message", [
    "Incorrect API key provided: sk-...", "invalid api_key", "Missing Credentials", "Billing hard limit reached",
    "You exceeded your current QUOTA", "Permission denied on resource", "Service account lacks access",
    "Organization org-123 is not verified",
])
def test_client_fault_messages_revealing_account_state_are_replaced(message):
    response = _chat_failing_with(InvalidRequestError(message, provider="openai"))
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "The model provider could not complete the request."
    assert message not in response.text
