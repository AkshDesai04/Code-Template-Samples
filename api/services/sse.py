"""
Server-Sent Events framing of a core event stream.

Each StreamEvent becomes one SSE event named after its type (text, reasoning,
tool_call, citation, usage, done) with a JSON ``data:`` line. A failure after
the response has started cannot change the HTTP status any more, so it is sent
as a terminal ``error`` event carrying the same safe envelope as a JSON error.
"""

import json
from typing import Any, Iterator

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from api.errors import classify_exception, error_body, log_failure
from api.services.serialization import to_jsonable
from core.llm_models.schemas import StreamEvent

SSE_MEDIA_TYPE: str = "text/event-stream"
SSE_HEADERS: dict[str, str] = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
ERROR_EVENT: str = "error"


def frame(event: str, data: Any) -> str:
    # json.dumps never emits a raw newline, so the payload always fits on one data: line.
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def event_data(event: StreamEvent) -> dict[str, Any]:
    payload = to_jsonable(event)
    payload.pop("type", None)
    return {key: value for key, value in payload.items() if value not in (None, "")}


def sse_frames(events: Iterator[StreamEvent], request_id: str | None) -> Iterator[str]:
    """
    Closing this generator closes ``events`` too: the core records usage in
    the event generator's ``finally``, which must run on disconnect as well.
    """
    try:
        for event in events:
            yield frame(event.type, event_data(event))
    except Exception as error:
        log_failure(error, request_id)
        classified = classify_exception(error)
        yield frame(ERROR_EVENT, error_body(classified.error_type, classified.message, request_id,
                                            provider=classified.provider)["error"])
    finally:
        close = getattr(events, "close", None)
        if close is not None:
            close()


class ClosingStreamingResponse(StreamingResponse):
    """
    Starlette drives a sync iterator from a worker thread and, when the client
    disconnects, simply stops pulling from it; the generator would only be
    closed whenever it happens to be garbage collected. This closes it
    deterministically once the response ends, however it ends.
    """

    def __init__(self, frames: Iterator[str]):
        super().__init__(frames, media_type=SSE_MEDIA_TYPE, headers=SSE_HEADERS)
        self._frames = frames

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self._close_frames)

    def _close_frames(self) -> None:
        close = getattr(self._frames, "close", None)
        if close is None:
            return
        try:
            close()
        except ValueError:
            # Still executing in a worker thread: it ends on its own and its finally runs then.
            pass


def sse_response(events: Iterator[StreamEvent], request_id: str | None) -> ClosingStreamingResponse:
    return ClosingStreamingResponse(sse_frames(events, request_id))
