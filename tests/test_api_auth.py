"""
The authentication middleware: keys are checked from the headers before any
body byte is read, failures are throttled per IP, and the router dependency
reuses the middleware's verdict.
"""

import asyncio
import json
from typing import Any
from unittest.mock import patch

import pytest

from api.main import create_app
from api.security.auth import ApiKeyAuthenticator
from tests.test_api_helpers import API_KEY, AUTH, make_client, make_settings

pytestmark = [pytest.mark.api, pytest.mark.unit]

BODY: bytes = b'{"prompt": "hi"}'


def _call_asgi(app: Any, headers: dict[str, str], path: str = "/v1/chat") -> tuple[int, dict[str, str], Any, int]:
    """Drives the app at the ASGI level, counting how often it pulls the request body."""
    reads = 0
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": BODY, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    raw_headers = [(b"content-type", b"application/json"), (b"content-length", str(len(BODY)).encode())]
    raw_headers += [(name.lower().encode(), value.encode()) for name, value in headers.items()]
    scope = {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": raw_headers, "client": ("203.0.113.9", 5000), "server": ("testserver", 80),
             "scheme": "http", "http_version": "1.1", "root_path": ""}
    asyncio.run(app(scope, receive, send))
    start = next(message for message in sent if message["type"] == "http.response.start")
    response_headers = {name.decode(): value.decode() for name, value in start["headers"]}
    body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return start["status"], response_headers, json.loads(body), reads


def _app_with_fake_llm(**overrides: Any) -> Any:
    client, _ = make_client(make_settings(**overrides))
    return client.app


def test_anonymous_request_is_rejected_before_the_body_is_read():
    status, headers, body, reads = _call_asgi(_app_with_fake_llm(), {})
    assert status == 401 and reads == 0
    assert headers["www-authenticate"] == "Bearer"
    assert body["error"]["type"] == "authentication_error"
    assert body["error"]["request_id"] == headers["x-request-id"]


def test_authenticated_request_reads_the_body():
    status, _, _, reads = _call_asgi(_app_with_fake_llm(), AUTH)
    assert status == 200 and reads >= 1


def test_oversized_anonymous_body_gets_401_not_413():
    client, fake = make_client(make_settings(max_request_bytes=2048))
    response = client.post("/v1/chat", json={"prompt": "x" * 4096})
    assert response.status_code == 401 and fake.modules == []


def test_failed_authentication_is_throttled_per_ip():
    client, _ = make_client(make_settings(auth_failures_per_minute=2))
    bad = {"Authorization": "Bearer wrong-key-0123456789abcdef"}
    assert [client.get("/v1/providers", headers=bad).status_code for _ in range(2)] == [401, 401]
    limited = client.get("/v1/providers", headers=bad)
    assert limited.status_code == 429 and int(limited.headers["retry-after"]) >= 1
    assert limited.json()["error"]["type"] == "rate_limited"
    # A valid key from the same address is not locked out by someone else's failures.
    assert client.get("/ready", headers=AUTH).status_code == 200


def test_public_paths_need_no_key_and_are_never_throttled():
    client, _ = make_client(make_settings(auth_failures_per_minute=1))
    assert all(client.get("/health").status_code == 200 for _ in range(3))


def test_key_is_verified_once_per_request():
    client, _ = make_client()
    with patch.object(ApiKeyAuthenticator, "identify", autospec=True, side_effect=ApiKeyAuthenticator.identify) as spy:
        assert client.get("/ready", headers=AUTH).status_code == 200
    assert spy.call_count == 1


def test_auth_disabled_mode_still_works_and_rate_limits_by_ip():
    client, _ = make_client(make_settings(api_keys=None, api_auth_disabled=True, rate_limit_per_minute=1))
    assert client.get("/ready").status_code == 200
    assert client.get("/ready").status_code == 429


def test_dependency_fails_closed_without_the_middleware():
    """Routers mounted elsewhere (no middleware) still verify the key themselves."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api.errors import register_exception_handlers
    from api.routers import health
    from api.security.rate_limit import RateLimiter

    settings = make_settings()
    bare = FastAPI()
    bare.state.settings = settings
    bare.state.authenticator = create_app(settings).state.authenticator
    bare.state.rate_limiter = RateLimiter(100, 10)
    register_exception_handlers(bare)
    bare.include_router(health.router)
    client = TestClient(bare, raise_server_exceptions=False)
    assert client.get("/ready").status_code == 401
    assert client.get("/ready", headers={"X-API-Key": API_KEY}).status_code == 200
