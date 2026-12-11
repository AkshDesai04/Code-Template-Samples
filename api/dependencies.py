"""
Request-scoped dependencies shared by the routers: who is calling, and may they.
"""

from fastapi import Request

from api.errors import ApiError
from api.security.auth import authenticate
from api.security.auth_middleware import RATE_LIMITED_MESSAGE, client_ip_from_scope
from api.security.rate_limit import RateLimiter


def client_ip(request: Request) -> str:
    """See ``client_ip_from_scope``: the proxy header is only trusted when configured."""
    return client_ip_from_scope(request.scope, request.app.state.settings.trust_proxy_headers)


def authorize(request: Request) -> str | None:
    """
    Reuses the authentication middleware's verdict (it ran before the body was
    read), then rate-limits by API key, or by client IP when auth is disabled.
    """
    caller = authenticate(request)
    limiter: RateLimiter = request.app.state.rate_limiter
    decision = limiter.check(caller or f"ip:{client_ip(request)}")
    if not decision.allowed:
        raise ApiError(429, "rate_limited", RATE_LIMITED_MESSAGE, {"Retry-After": str(decision.retry_after)})
    return caller
