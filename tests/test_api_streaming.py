"""
SSE framing of ``stream: true`` chat responses, mid-stream failures, and
closing the core's event generator however the stream ends.
"""

import json

import anyio
import pytest

from api.services.sse import ClosingStreamingResponse, sse_frames
from core.llm_models.errors import AuthenticationError, ProviderUnavailableError, RateLimitError
from tests.test_api_helpers import AUTH, make_client, text_events

pytestmark = [pytest.mark.api, pytest.mark.unit]

STREAM_BODY = {"prompt": "hi", "stream": True}


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


class TrackedEvents:
    """An event iterator that records whether it was closed."""

    def __init__(self, events, error: Exception | None = None):
        self._events = iter(events)
        self._error = error
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._events)
        except StopIteration:
            if self._error is not None:
                raise self._error
            raise

    def close(self) -> None:
        self.closed = True


def test_stream_frames_each_event_with_its_type():
    client, fake = make_client()
    fake.events = lambda: iter(text_events("Hel", "lo"))
    response = client.post("/v1/chat", headers=AUTH, json=STREAM_BODY)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["text", "text", "usage", "done"]
    assert events[0][1] == {"text": "Hel"}
    assert events[2][1]["usage"]["input_tokens"] == 3
    assert events[3][1]["response"]["text"] == "Hello"
    assert fake.modules[0].stream is True


def test_mid_stream_failure_ends_with_a_safe_error_event():
    client, fake = make_client()
    tracked = TrackedEvents(text_events("partial")[:1], ProviderUnavailableError("secret upstream detail", provider="openai"))
    fake.events = lambda: tracked
    response = client.post("/v1/chat", headers=AUTH, json=STREAM_BODY)
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["text", "error"]
    error = events[-1][1]
    assert error["type"] == "upstream_error" and "secret" not in error["message"]
    assert error["request_id"] == response.headers["x-request-id"]
    assert tracked.closed


def test_mid_stream_unexpected_exception_is_generic():
    frames = list(sse_frames(TrackedEvents([], RuntimeError("boom at /srv/app.py")), "rid-1"))
    name, data = parse_sse("".join(frames))[0]
    assert name == "error" and data == {"type": "internal_error", "message": "An internal error occurred.",
                                        "request_id": "rid-1"}


def test_failure_before_the_first_event_is_a_normal_http_error():
    client, fake = make_client()

    def failing_open():
        raise RateLimitError("slow down", provider="openai", retry_after=2.5)

    fake.events = failing_open
    response = client.post("/v1/chat", headers=AUTH, json=STREAM_BODY)
    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"


def test_upstream_auth_failure_inside_stream_is_opaque():
    frames = "".join(sse_frames(TrackedEvents([], AuthenticationError("invalid x-api-key sk-123", provider="anthropic")), "r"))
    name, data = parse_sse(frames)[0]
    assert name == "error" and data["type"] == "upstream_error" and "sk-123" not in frames


def test_closing_the_frames_closes_the_core_generator():
    tracked = TrackedEvents(text_events("a", "b"))
    frames = sse_frames(tracked, "r")
    next(frames)
    frames.close()
    assert tracked.closed


def test_response_closes_generator_when_the_client_disconnects():
    tracked = TrackedEvents(text_events("a", "b", "c"))
    response = ClosingStreamingResponse(sse_frames(tracked, "r"))

    async def run() -> None:
        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                raise OSError("client went away")

        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        with pytest.raises(Exception):
            await response(scope, receive, send)

    anyio.run(run)
    assert tracked.closed
