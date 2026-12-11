"""
Rejects request bodies larger than ``MAX_REQUEST_BYTES``.

Two checks, because Content-Length alone is not enough: a declared length over
the limit is refused before anything is read, and the bytes actually received
are counted as they stream in, so a chunked upload (no Content-Length) or a
lying header cannot get past it.
"""

import json

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

TOO_LARGE_STATUS: int = 413
TOO_LARGE_MESSAGE: str = "The request body is too large."
CONTENT_LENGTH_HEADER: bytes = b"content-length"


class _BodyTooLarge(HTTPException):
    """
    Raised from inside ``receive`` to abort the app mid-read. It is an
    HTTPException because FastAPI turns any other exception raised while
    reading the body into a generic 400.
    """

    def __init__(self) -> None:
        super().__init__(TOO_LARGE_STATUS, TOO_LARGE_MESSAGE)


def _declared_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", []):
        if name == CONTENT_LENGTH_HEADER:
            try:
                return int(value)
            except ValueError:
                return None
    return None


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = _declared_length(scope)
        if declared is not None and declared > self.max_bytes:
            await self._reject(scope, send)
            return

        received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge()
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if response_started:
                raise
            await self._reject(scope, send)

    @staticmethod
    async def _reject(scope: Scope, send: Send) -> None:
        request_id = scope.get("state", {}).get("request_id")
        body = json.dumps(
            {"error": {"type": "request_too_large", "message": TOO_LARGE_MESSAGE, "request_id": request_id}}
        ).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"connection", b"close"),
        ]
        await send({"type": "http.response.start", "status": TOO_LARGE_STATUS, "headers": headers})
        await send({"type": "http.response.body", "body": body})
