"""
Translates an Anthropic message stream into normalised StreamEvents.

Text and thinking deltas are relayed as they arrive. Tool calls, citations and
the replayable content blocks are taken from the SDK's assembled final message
instead of being rebuilt from ``input_json`` fragments: the SDK already does
that parsing, and doing it twice would be a second place for bugs.
"""

from typing import Any, ContextManager, Iterator

from core.llm_models.providers.anthropic.media_handler import PROVIDER_NAME
from core.llm_models.providers.anthropic.response_handler import (
    TEXT_BREAK,
    block_to_dict,
    citations_in,
    field,
    finish_reason,
    tool_calls_in,
    usage_from,
)
from core.llm_models.schemas.results import StreamEvent, Usage
from core.llm_models.streaming import StreamAccumulator


class StreamTranslator:
    def __init__(self, model: str):
        self.accumulator = StreamAccumulator(provider=PROVIDER_NAME, model=model)
        self._usage = Usage()
        self._has_text = False
        # Set when a non-text block interrupts the text, matching join_text.
        self._break_pending = False

    def handle(self, event: Any) -> Iterator[StreamEvent]:
        event_type = field(event, "type")
        if event_type == "message_start":
            message = field(event, "message")
            self.accumulator.response_id = field(message, "id")
            self._usage = usage_from(field(message, "usage"))
            yield self.accumulator.record_usage(self._usage, raw=event)
        elif event_type == "content_block_start":
            if field(field(event, "content_block"), "type") != "text" and self._has_text:
                self._break_pending = True
        elif event_type == "content_block_delta":
            yield from self._delta(field(event, "delta"), event)
        elif event_type == "message_delta":
            output_tokens = field(field(event, "usage"), "output_tokens")
            if output_tokens is not None:
                self._usage = self._usage.model_copy(update={"output_tokens": output_tokens})
                yield self.accumulator.record_usage(self._usage, raw=event)

    def _delta(self, delta: Any, event: Any) -> Iterator[StreamEvent]:
        delta_type = field(delta, "type")
        if delta_type == "thinking_delta":
            yield from self.accumulator.reasoning(field(delta, "thinking"), raw=event)
        elif delta_type == "text_delta" and field(delta, "text"):
            text = field(delta, "text")
            if self._break_pending:
                text, self._break_pending = TEXT_BREAK + text, False
            self._has_text = True
            yield from self.accumulator.text(text, raw=event)

    def finish(self, final: Any) -> Iterator[StreamEvent]:
        """Emits what only the complete message knows, then the ``done`` event."""
        blocks = list(field(final, "content") or [])
        for call in tool_calls_in(blocks):
            yield self.accumulator.tool_call(call, raw=final)
        for citation in citations_in(blocks):
            yield self.accumulator.citation(citation, raw=final)

        self.accumulator.finish_reason = finish_reason(field(final, "stop_reason"))
        self.accumulator.response_id = field(final, "id") or self.accumulator.response_id
        self.accumulator.provider_content = [block_to_dict(block) for block in blocks]
        yield self.accumulator.record_usage(usage_from(field(final, "usage")), raw=final)
        yield from self.accumulator.finish(raw=final)


def stream_events(stream_manager: ContextManager[Any], model: str) -> Iterator[StreamEvent]:
    """Consumes ``messages.stream(...)``; the context manager closes the connection."""
    translator = StreamTranslator(model)
    with stream_manager as stream:
        for event in stream:
            yield from translator.handle(event)
        final = stream.get_final_message()
    yield from translator.finish(final)
