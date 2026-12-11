"""
Application factory. ``uvicorn api.main:app`` serves the module-level app;
tests and embedding applications call ``create_app(Settings(...))``.

Middleware order matters and is listed outermost first:

1. security headers - so every response, rejections included, carries them;
2. request context (id, access log, last-resort 500) - so a 401/413/429 from
   any inner layer carries an ``X-Request-ID``;
3. CORS - answers preflights (which carry no API key) and adds CORS headers to
   rejections too, so browsers can read the error;
4. trusted hosts - a wrong Host header is refused before any key is checked;
5. authentication - decided from the headers alone, before a single body byte
   is read, so anonymous clients cannot make the server read or spool bodies,
   and their failures are throttled per IP;
6. body-size limit - counts the bytes only authenticated callers send;
7. routes (body parsing, then the ``authorize`` dependency's per-key limit).
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api.config import Settings, get_settings
from api.errors import register_exception_handlers
from api.middleware.request_context import REQUEST_ID_HEADER, RequestContextMiddleware
from api.routers import chat, embeddings, files, health, media, models, tokens
from api.security.auth import build_authenticator
from api.security.auth_middleware import AuthenticationMiddleware
from api.security.body_limit import BodySizeLimitMiddleware
from api.security.headers import SecurityHeadersMiddleware
from api.security.rate_limit import RateLimiter

APP_TITLE: str = "LLM Project Template API"
APP_VERSION: str = "1.0.0"
DOCS_URL: str = "/docs"
OPENAPI_URL: str = "/openapi.json"
CORS_METHODS: list[str] = ["GET", "POST", "DELETE"]
CORS_HEADERS: list[str] = ["Authorization", "X-API-Key", "Content-Type", REQUEST_ID_HEADER]
CORS_EXPOSED_HEADERS: list[str] = [REQUEST_ID_HEADER, "Retry-After"]
HEALTH_PATH: str = "/health"
SWAGGER_REDIRECT_URL: str = "/docs/oauth2-redirect"
ROUTERS = (health.router, models.router, chat.router, tokens.router, embeddings.router, media.router, files.router)


def _public_paths(settings: Settings) -> set[str]:
    """Paths served without an API key: the liveness probe, plus the docs when they are on."""
    paths = {HEALTH_PATH}
    if settings.docs_visible:
        paths |= {DOCS_URL, OPENAPI_URL, SWAGGER_REDIRECT_URL}
    return paths


def _add_middleware(app: FastAPI, settings: Settings) -> None:
    # add_middleware wraps what is already there, so the innermost goes first.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(
        AuthenticationMiddleware,
        authenticator=app.state.authenticator,
        failure_limiter=RateLimiter(settings.auth_failures_per_minute, settings.rate_limit_max_clients),
        public_paths=_public_paths(settings),
        trust_proxy_headers=settings.trust_proxy_headers,
    )
    if settings.allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    if settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allow_origins,
            allow_credentials=settings.cors_allow_credentials,
            allow_methods=CORS_METHODS,
            allow_headers=CORS_HEADERS,
            expose_headers=CORS_EXPOSED_HEADERS,
        )
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(SecurityHeadersMiddleware, hsts=settings.is_production)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Builds the app; raises at startup (fail closed) when authentication is not configured."""
    settings = settings or get_settings()
    docs_url = DOCS_URL if settings.docs_visible else None
    app = FastAPI(
        title=APP_TITLE,
        version=APP_VERSION,
        docs_url=docs_url,
        redoc_url=None,
        openapi_url=OPENAPI_URL if docs_url else None,
    )
    app.state.settings = settings
    app.state.authenticator = build_authenticator(settings)
    app.state.rate_limiter = RateLimiter(settings.rate_limit_per_minute, settings.rate_limit_max_clients)

    register_exception_handlers(app)
    _add_middleware(app, settings)
    for router in ROUTERS:
        app.include_router(router)
    return app


def __getattr__(name: str) -> FastAPI:
    """
    Builds the module-level ``app`` on first access (PEP 562) rather than at
    import, so importing ``create_app`` in tests does not need production
    configuration, while ``uvicorn api.main:app`` still fails closed at startup.
    """
    if name != "app":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    application = create_app()
    globals()["app"] = application
    return application
