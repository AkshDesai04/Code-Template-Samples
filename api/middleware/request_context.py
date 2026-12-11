"""
Request id, access log and last-resort error handling, as one pure ASGI middleware.

It sits just inside the security-headers middleware and outside all the others,
so each response, including the 413 from the body limit and the generic 500
below, carries an ``X-Request-ID`` and the security headers. Unexpected
exceptions are turned into the error
envelope here rather than by a FastAPI ``Exception`` handler, because
Starlette runs that handler outside all user middleware, where those headers
would be missing.
"""

import re
import time
import uuid

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.errors import classified_response, classify_exception, log_failure
from utils.logging import get_logger

logger = get_logger("API.Access")

REQUEST_ID_HEADER: str = "X-Request-ID"
REQUEST_ID_HEADER_RAW: bytes = b"x-request-id"
# Inbound ids are echoed into headers and logs, so only a short, plain token is trusted.
SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
MILLISECONDS: float = 1000.0


def resolve_request_id(scope: Scope) -> str:
    for name, value in scope.get("headers", []):
        if name == REQUEST_ID_HEADER_RAW:
            candidate = value.decode("latin-1")
            if SAFE_REQUEST_ID.match(candidate):
                return candidate
            break
    return uuid.uuid4().hex


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = resolve_request_id(scope)
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as error:
            log_failure(error, request_id)
            if response_started:
                raise
            response = classified_response(classify_exception(error), request_id)
            await response(scope, receive, send_with_id)
        finally:
            # Method, path, status, timing and caller hash only: never bodies,
            # query strings or headers, which may carry prompts or keys.
            elapsed = (time.perf_counter() - started) * MILLISECONDS
            caller = state.get("caller_id", "-")
            logger.info(
                f"[{request_id}] {scope.get('method')} {scope.get('path')} -> {status_code} "
                f"in {elapsed:.0f}ms caller={caller}"
            )
