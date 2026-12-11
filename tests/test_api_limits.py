"""
Cost and abuse controls: rate limiting, body/upload size, allow-list, caps.
"""

import pytest

from api.security.rate_limit import RateLimiter
from core.llm_models.request_resolver import resolve_request
from tests.test_api_helpers import AUTH, make_client, make_settings

pytestmark = [pytest.mark.api, pytest.mark.unit]

PROMPT = {"prompt": "hi"}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_rate_limit_returns_429_with_retry_after():
    client, _ = make_client(make_settings(rate_limit_per_minute=2))
    assert client.get("/ready", headers=AUTH).status_code == 200
    assert client.get("/ready", headers=AUTH).status_code == 200
    limited = client.get("/ready", headers=AUTH)
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert limited.json()["error"]["type"] == "rate_limited"


def test_rate_limiter_refills_and_keeps_memory_bounded():
    clock = FakeClock()
    limiter = RateLimiter(per_minute=60, max_clients=3, clock=clock)
    assert all(limiter.check("a").allowed for _ in range(60))
    denied = limiter.check("a")
    assert not denied.allowed and denied.retry_after == 1
    clock.now = 1.0
    assert limiter.check("a").allowed
    for key in ("b", "c", "d", "e"):
        limiter.check(key)
    assert len(limiter) <= 3
    clock.now = 1000.0
    limiter.check("f")
    assert len(limiter) == 1


def test_rate_limit_zero_disables_it():
    assert RateLimiter(per_minute=0, max_clients=1).check("x").allowed


def test_declared_oversized_body_is_rejected_early():
    client, fake = make_client(make_settings(max_request_bytes=2048))
    response = client.post("/v1/chat", headers=AUTH, json={"prompt": "x" * 4096})
    assert response.status_code == 413
    assert response.json()["error"]["type"] == "request_too_large"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert fake.modules == []


def test_chunked_oversized_body_is_rejected_while_reading():
    client, fake = make_client(make_settings(max_request_bytes=2048))

    def chunks():
        yield b'{"prompt": "'
        for _ in range(10):
            yield b"x" * 512
        yield b'"}'

    headers = {**AUTH, "Content-Type": "application/json"}
    response = client.post("/v1/chat", headers=headers, content=chunks())
    assert response.status_code == 413
    assert fake.modules == []


def test_max_tokens_is_defaulted_and_capped():
    client, fake = make_client(make_settings(max_output_tokens=500))
    client.post("/v1/chat", headers=AUTH, json=PROMPT)
    client.post("/v1/chat", headers=AUTH, json={**PROMPT, "max_tokens": 10_000})
    client.post("/v1/chat", headers=AUTH, json={**PROMPT, "max_tokens": 100})
    assert [module.max_tokens for module in fake.modules] == [500, 500, 100]


def test_server_owns_timeout_retries_and_fallback_chain():
    client, fake = make_client(make_settings(llm_timeout_seconds=12, llm_max_attempts=1))
    client.post("/v1/chat", headers=AUTH, json={**PROMPT, "model": "openai/gpt-4o"})
    module = fake.modules[0]
    assert module.models == []  # Base's built-in Gemini fallbacks must not sneak in
    request = resolve_request(module)
    assert (request.timeout, request.max_attempts, request.model) == (12, 1, "openai/gpt-4o")


@pytest.mark.parametrize("body", [
    {"model": "openai/o1-pro"},
    {"models": ["openai/gpt-4o", "openai/o1-pro"]},
    {"model": "claude/claude-opus-4"},
])
def test_allow_list_checks_every_model_in_canonical_form(body):
    settings = make_settings(allowed_models="openai/gpt-4o*,gemini/gemini-2.5-*")
    client, fake = make_client(settings)
    response = client.post("/v1/chat", headers=AUTH, json={**PROMPT, **body})
    assert response.status_code == 403
    assert response.json()["error"]["type"] == "model_not_allowed"
    assert fake.modules == []


def test_allow_list_accepts_aliases_and_builds_the_chain():
    client, fake = make_client(make_settings(allowed_models="gemini/gemini-2.5-*,openai/gpt-4o*"))
    body = {**PROMPT, "models": ["google/gemini-2.5-pro", "openai/gpt-4o-mini"]}
    assert client.post("/v1/chat", headers=AUTH, json=body).status_code == 200
    assert (fake.modules[0].model, fake.modules[0].models) == ("google/gemini-2.5-pro", ["openai/gpt-4o-mini"])


def test_empty_allow_list_denies_outside_development_only():
    staging, _ = make_client(make_settings(environment="staging", allowed_models=[]))
    assert staging.post("/v1/chat", headers=AUTH, json=PROMPT).status_code == 403
    dev, _ = make_client(make_settings(allowed_models=[]))
    assert dev.post("/v1/chat", headers=AUTH, json=PROMPT).status_code == 200


def test_unprefixed_or_unknown_provider_models_are_rejected():
    client, _ = make_client()
    for model in ("gpt-4o", "acme/model"):
        response = client.post("/v1/chat", headers=AUTH, json={**PROMPT, "model": model})
        assert response.status_code == 400 and response.json()["error"]["type"] == "invalid_model"


@pytest.mark.parametrize("overrides,body", [
    ({"max_messages": 1}, {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]}),
    ({"max_tools": 1}, {**PROMPT, "tools": [{"name": "a"}, {"name": "b"}]}),
    ({"max_candidate_count": 1}, {**PROMPT, "candidate_count": 3}),
])
def test_request_caps(overrides, body):
    client, _ = make_client(make_settings(**overrides))
    response = client.post("/v1/chat", headers=AUTH, json=body)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "limit_exceeded"


def test_upload_limits_count_size_and_mime_type():
    client, fake = make_client(make_settings(max_upload_bytes=10, max_upload_files=1))
    form = {"request": '{"prompt": "describe"}'}
    too_many = [("files", ("a.png", b"1", "image/png")), ("files", ("b.png", b"2", "image/png"))]
    assert client.post("/v1/chat/upload", headers=AUTH, data=form, files=too_many).status_code == 400
    too_big = [("files", ("a.png", b"x" * 11, "image/png"))]
    assert client.post("/v1/chat/upload", headers=AUTH, data=form, files=too_big).status_code == 413
    bad_type = [("files", ("a.exe", b"MZ", "application/x-msdownload"))]
    assert client.post("/v1/chat/upload", headers=AUTH, data=form, files=bad_type).status_code == 415
    assert fake.modules == []


def test_embedding_batch_is_capped():
    client, _ = make_client(make_settings(max_embedding_inputs=2))
    body = {"model": "openai/text-embedding-3-small", "input": ["a", "b", "c"]}
    assert client.post("/v1/embeddings", headers=AUTH, json=body).status_code == 400


def test_upload_accepts_chat_json_over_one_mebibyte():
    client, fake = make_client()
    form = {"request": '{"prompt": "' + "x" * 1_500_000 + '"}'}
    files = [("files", ("a.png", b"\x89PNG", "image/png"))]
    assert client.post("/v1/chat/upload", headers=AUTH, data=form, files=files).status_code == 200
    assert len(fake.modules[0].messages[-1].text) == 1_500_000


def test_upload_bounds_the_number_of_form_fields():
    client, fake = make_client()
    form = {"request": '{"prompt": "hi"}', **{f"extra{index}": "x" for index in range(10)}}
    files = [("files", ("a.png", b"\x89PNG", "image/png"))]
    assert client.post("/v1/chat/upload", headers=AUTH, data=form, files=files).status_code == 400
    assert fake.modules == []


def test_llm_max_retries_is_read_as_a_deprecated_alias(monkeypatch):
    monkeypatch.setenv("LLM_MAX_RETRIES", "4")
    assert make_settings().llm_max_attempts == 4
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "5")
    assert make_settings().llm_max_attempts == 5
