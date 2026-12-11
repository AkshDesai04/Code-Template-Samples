"""
API-key authentication.

Keys are compared as SHA-256 digests with ``hmac.compare_digest`` against every
configured key, without an early exit, so neither the position of a match nor
the length of a key leaks through response timing. Callers are identified in
logs and rate-limit buckets by a short hash of their key, never the key itself.
"""

import hashlib
import hmac
from typing import Mapping, Sequence

from fastapi import Request

from api.config import Settings
from api.errors import ApiError
from utils.env import get_secret
from utils.logging import get_logger

logger = get_logger("API.Auth")

API_KEYS_SECRET_NAME: str = "API_KEYS"
KEY_SEPARATOR: str = ","
BEARER_SCHEME: str = "bearer"
AUTHORIZATION_HEADER: str = "authorization"
API_KEY_HEADER: str = "x-api-key"
CALLER_ID_LENGTH: int = 12
MIN_KEY_LENGTH: int = 16
UNAUTHENTICATED_MESSAGE: str = "A valid API key is required."
UNAUTHENTICATED_HEADERS: dict[str, str] = {"WWW-Authenticate": "Bearer"}
# Request-state keys the authentication middleware fills in, so the router
# dependency reuses its verdict instead of verifying the key a second time.
AUTH_CHECKED_STATE: str = "auth_checked"
CALLER_ID_STATE: str = "caller_id"


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def caller_id_for(key: str) -> str:
    """A short, stable, non-reversible label for a key, safe to log."""
    return "key_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:CALLER_ID_LENGTH]


def parse_keys(raw: str | None) -> list[str]:
    return [key.strip() for key in (raw or "").split(KEY_SEPARATOR) if key.strip()]


def load_api_keys(settings: Settings) -> list[str]:
    """Explicit settings win (tests, embedding apps); otherwise resolve through the secret store."""
    if settings.api_keys is not None:
        keys = parse_keys(settings.api_keys.get_secret_value())
    else:
        keys = parse_keys(get_secret(API_KEYS_SECRET_NAME, raise_error=False))
    short = [key for key in keys if len(key) < MIN_KEY_LENGTH]
    if short:
        raise RuntimeError(f"{len(short)} API key(s) are shorter than {MIN_KEY_LENGTH} characters; use long random keys.")
    return keys


class ApiKeyAuthenticator:
    def __init__(self, keys: Sequence[str], disabled: bool = False):
        if not keys and not disabled:
            raise RuntimeError(
                "No API keys are configured. Set API_KEYS, or set API_AUTH_DISABLED=true "
                "for local development only."
            )
        self.disabled = disabled
        self._digests: list[tuple[bytes, str]] = [(_digest(key), caller_id_for(key)) for key in keys]

    @property
    def configured(self) -> bool:
        return self.disabled or bool(self._digests)

    def identify(self, presented: str | None) -> str | None:
        """Returns the caller id for a valid key, else None. Runs in constant time over the key set."""
        if presented is None:
            return None
        candidate = _digest(presented)
        caller: str | None = None
        for digest, caller_id in self._digests:
            if hmac.compare_digest(candidate, digest):
                caller = caller_id
        return caller


def presented_key(headers: Mapping[str, str]) -> str | None:
    """Reads ``Authorization: Bearer <key>`` first, then ``X-API-Key`` (headers matched case-insensitively)."""
    authorization = headers.get(AUTHORIZATION_HEADER)
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == BEARER_SCHEME and token.strip():
            return token.strip()
    api_key = headers.get(API_KEY_HEADER)
    return api_key.strip() if api_key and api_key.strip() else None


def authenticate(request: Request) -> str | None:
    """
    Returns the caller id, or None when auth is disabled. Raises 401 otherwise.

    Normally the authentication middleware has already decided before the body
    was read; its verdict is reused. The check below only runs when the routers
    are mounted without that middleware, and then fails closed the same way.
    """
    if getattr(request.state, AUTH_CHECKED_STATE, False):
        return getattr(request.state, CALLER_ID_STATE, None)
    authenticator: ApiKeyAuthenticator = request.app.state.authenticator
    if authenticator.disabled:
        return None
    caller = authenticator.identify(presented_key(request.headers))
    if caller is None:
        raise ApiError(401, "authentication_error", UNAUTHENTICATED_MESSAGE, dict(UNAUTHENTICATED_HEADERS))
    setattr(request.state, CALLER_ID_STATE, caller)
    return caller


def build_authenticator(settings: Settings) -> ApiKeyAuthenticator:
    """Fails closed at startup when no keys exist and auth was not explicitly disabled."""
    if settings.api_auth_disabled:
        if settings.is_production:
            raise RuntimeError("API_AUTH_DISABLED cannot be used when ENVIRONMENT=production.")
        logger.warning(
            "!!! API AUTHENTICATION IS DISABLED (API_AUTH_DISABLED=true). Every endpoint is open to "
            "anyone who can reach this server. Never run this way outside local development. !!!"
        )
        return ApiKeyAuthenticator([], disabled=True)
    return ApiKeyAuthenticator(load_api_keys(settings))
