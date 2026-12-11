"""
API-key authentication as a pure ASGI middleware, run before any body is read.

FastAPI parses JSON and multipart bodies before router-level dependencies run,
so a dependency alone would let an anonymous client make the server read and
spool a full-size body before answering 401. This middleware decides from the
headers only and records its verdict in the request state, where
``api.security.auth.authenticate`` picks it up instead of verifying again.

Failed attempts are throttled per client IP with a separate, bounded set of
buckets: after ``AUTH_FAILURES_PER_MINUTE`` failures an IP gets 429 instead of
401. Valid keys are never throttled here (callers behind a shared NAT must not
be locked out by someone else's failures); their own limit is applied later.
"""

from typing import Collection

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from api.errors import error_body
from api.security.auth import (
    AUTH_CHECKED_STATE, CALLER_ID_STATE, UNAUTHENTICATED_HEADERS, UNAUTHENTICATED_MESSAGE,
    ApiKeyAuthenticator, presented_key,
)
from api.security.rate_limit import RateLimiter

FORWARDED_FOR_HEADER: str = "x-forwarded-for"
UNKNOWN_CLIENT: str = "unknown"
RATE_LIMITED_MESSAGE: str = "Too many requests; retry later."
# The body is never read on rejection; closing tells the server not to drain it for keep-alive.
CLOSE_HEADERS: dict[str, str] = {"Connection": "close"}


def client_ip_from_scope(scope: Scope, trust_proxy_headers: bool) -> str:
    """
    The peer address, or the address our own reverse proxy recorded when
    TRUST_PROXY_HEADERS is on. The right-most X-Forwarded-For entry is the one
    the nearest proxy appended; entries to its left are client-supplied and
    could be forged to dodge a rate limit.
    """
    if trust_proxy_headers:
        forwarded = Headers(scope=scope).get(FORWARDED_FOR_HEADER, "")
        hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
        if hops:
            return hops[-1]
    client = scope.get("client")
    return client[0] if client else UNKNOWN_CLIENT


class AuthenticationMiddleware:
    def __init__(self, app: ASGIApp, authenticator: ApiKeyAuthenticator, failure_limiter: RateLimiter,
                 public_paths: Collection[str], trust_proxy_headers: bool = False):
        self.app = app
        self.authenticator = authenticator
        self.failure_limiter = failure_limiter
        self.public_paths = frozenset(public_paths)
        self.trust_proxy_headers = trust_proxy_headers

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") in self.public_paths:
            await self.app(scope, receive, send)
            return

        state = scope.setdefault("state", {})
        if self.authenticator.disabled:
            # Development mode: the dependency still rate-limits by client IP.
            state[AUTH_CHECKED_STATE] = True
            await self.app(scope, receive, send)
            return

        caller = self.authenticator.identify(presented_key(Headers(scope=scope)))
        if caller is not None:
            state[AUTH_CHECKED_STATE] = True
            state[CALLER_ID_STATE] = caller
            await self.app(scope, receive, send)
            return

        decision = self.failure_limiter.check(f"ip:{client_ip_from_scope(scope, self.trust_proxy_headers)}")
        request_id = state.get("request_id")
        if decision.allowed:
            body = error_body("authentication_error", UNAUTHENTICATED_MESSAGE, request_id)
            response = JSONResponse(body, status_code=401, headers={**UNAUTHENTICATED_HEADERS, **CLOSE_HEADERS})
        else:
            body = error_body("rate_limited", RATE_LIMITED_MESSAGE, request_id)
            headers = {"Retry-After": str(decision.retry_after), **CLOSE_HEADERS}
            response = JSONResponse(body, status_code=429, headers=headers)
        await response(scope, receive, send)
