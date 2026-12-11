"""
API authentication, fail-closed startup, hardening headers and request ids.
"""

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from api.config import Settings
from api.main import create_app
from api.security.auth import ApiKeyAuthenticator, caller_id_for
from tests.test_api_helpers import API_KEY, AUTH, OTHER_KEY, make_client, make_settings

pytestmark = [pytest.mark.api, pytest.mark.unit]


def test_missing_key_is_rejected_with_envelope():
    client, _ = make_client()
    response = client.get("/v1/providers")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    error = response.json()["error"]
    assert error["type"] == "authentication_error"
    assert error["request_id"] == response.headers["x-request-id"]


@pytest.mark.parametrize("headers", [
    {"Authorization": "Bearer wrong-key-0123456789abcdef"},
    {"Authorization": f"Basic {API_KEY}"},
    {"X-API-Key": "wrong-key-0123456789abcdef"},
])
def test_wrong_key_is_rejected(headers):
    client, _ = make_client()
    assert client.get("/v1/providers", headers=headers).status_code == 401


@pytest.mark.parametrize("headers", [AUTH, {"X-API-Key": OTHER_KEY}, {"authorization": f"bearer {API_KEY}"}])
def test_valid_key_is_accepted(headers):
    client, _ = make_client()
    with patch("api.routers.models.get_provider_class", side_effect=ImportError("sdk missing")):
        assert client.get("/v1/providers", headers=headers).status_code == 200


def test_liveness_needs_no_auth_but_readiness_does():
    client, _ = make_client()
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 401
    assert client.get("/ready", headers=AUTH).json()["status"] == "ready"


def test_readiness_reports_missing_allow_list_outside_development():
    client, _ = make_client(make_settings(environment="staging", allowed_models=[]))
    response = client.get("/ready", headers=AUTH)
    assert response.status_code == 503
    assert response.json()["checks"]["model_allow_list"] is False


def test_identify_compares_against_every_key_without_early_exit():
    keys = [f"key-number-{index:02d}-abcdefghijkl" for index in range(5)]
    authenticator = ApiKeyAuthenticator(keys)
    with patch("api.security.auth.hmac.compare_digest", wraps=__import__("hmac").compare_digest) as compare:
        assert authenticator.identify(keys[0]) == caller_id_for(keys[0])
    assert compare.call_count == len(keys)
    assert authenticator.identify("nope") is None
    assert authenticator.identify(None) is None


def test_startup_fails_closed_without_keys():
    with patch("api.security.auth.get_secret", return_value=None):
        with pytest.raises(RuntimeError, match="No API keys"):
            create_app(Settings(_env_file=None, environment="development"))


def test_keys_are_resolved_through_the_secret_store():
    with patch("api.security.auth.get_secret", return_value=f" {API_KEY} , ") as get_secret:
        client, _ = make_client(make_settings(api_keys=None))
    get_secret.assert_called_once_with("API_KEYS", raise_error=False)
    assert client.get("/ready", headers=AUTH).status_code == 200


def test_short_keys_are_refused_at_startup():
    with pytest.raises(RuntimeError, match="shorter"):
        create_app(make_settings(api_keys="short"))


def test_auth_disabled_requires_explicit_flag_and_never_in_production():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="production", api_auth_disabled=True)
    client, _ = make_client(make_settings(api_keys=None, api_auth_disabled=True))
    assert client.get("/ready").status_code == 200


def test_unset_environment_defaults_to_production():
    assert Settings(_env_file=None).environment == "production"


def test_security_headers_and_hsts_in_production():
    client, _ = make_client(make_settings(environment="production"))
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "no-store"
    assert "max-age" in response.headers["strict-transport-security"]
    dev_client, _ = make_client()
    assert "strict-transport-security" not in dev_client.get("/health").headers


def test_request_id_is_echoed_when_safe_and_replaced_otherwise():
    client, _ = make_client()
    assert client.get("/health", headers={"X-Request-ID": "abc-12345678"}).headers["x-request-id"] == "abc-12345678"
    replaced = client.get("/health", headers={"X-Request-ID": "bad id\twith<junk>"}).headers["x-request-id"]
    assert replaced != "bad id\twith<junk>" and len(replaced) == 32


def test_docs_are_off_in_production_and_on_in_development():
    prod, _ = make_client(make_settings(environment="production"))
    # Disabled docs are not public paths: anonymous callers cannot even probe for them.
    assert prod.get("/docs").status_code == 401
    assert prod.get("/docs", headers=AUTH).status_code == 404
    assert prod.get("/openapi.json", headers=AUTH).status_code == 404
    dev, _ = make_client()
    assert dev.get("/openapi.json").status_code == 200
    assert dev.get("/docs").status_code == 200


def test_cors_is_off_by_default_and_rejects_wildcard_with_credentials():
    client, _ = make_client()
    response = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers
    with pytest.raises(ValidationError):
        make_settings(cors_allow_origins="*", cors_allow_credentials=True)
    cors_client, _ = make_client(make_settings(cors_allow_origins="https://app.example"))
    allowed = cors_client.get("/health", headers={"Origin": "https://app.example"})
    assert allowed.headers["access-control-allow-origin"] == "https://app.example"


def test_trusted_hosts_reject_unknown_host_header():
    client, _ = make_client(make_settings(allowed_hosts="api.example.com"))
    assert client.get("/health").status_code == 400
    assert client.get("/health", headers={"Host": "api.example.com"}).status_code == 200
