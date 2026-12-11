"""
Responses API stream events -> neutral StreamEvents.

Text and reasoning are relayed as their deltas arrive; a function call is
relayed once its item is complete. Everything else (usage, citations,
generated images, the finish reason, the replayable output items) is read
from the final response the terminal event carries, using the same parser as
non-streaming calls so the two paths cannot drift apart.
"""

from typing import Any, Iterable, Iterator

from core.llm_models.errors import ProviderUnavailableError
from core.llm_models.providers.openai.client import PROVIDER_NAME
from core.llm_models.providers.openai.errors import response_failure
from core.llm_models.providers.openai.responses_handler import parse_response, to_tool_call
from core.llm_models.schemas import GenerationRequest, StreamEvent
from core.llm_models.streaming import StreamAccumulator

TEXT_DELTA: str = "response.output_text.delta"
REASONING_DELTAS: frozenset = frozenset({"response.reasoning_summary_text.delta", "response.reasoning_text.delta"})
ITEM_DONE: str = "response.output_item.done"
FUNCTION_CALL_ITEM: str = "function_call"
# Each carries the final response; for response.failed, parse_response raises its error.
TERMINAL_EVENTS: frozenset = frozenset({"response.completed", "response.incomplete", "response.failed"})
ERROR_EVENT: str = "error"


def stream_response(events: Iterable[Any], request: GenerationRequest) -> Iterator[StreamEvent]:
    accumulator = StreamAccumulator(provider=PROVIDER_NAME, model=request.model)
    final: Any = None
    last_event: Any = None

    for event in events:
        last_event = event
        kind = getattr(event, "type", None)
        if kind == TEXT_DELTA:
            yield from accumulator.text(event.delta, raw=event)
        elif kind in REASONING_DELTAS:
            yield from accumulator.reasoning(event.delta, raw=event)
        elif kind == ITEM_DONE and getattr(event.item, "type", None) == FUNCTION_CALL_ITEM:
            yield accumulator.tool_call(to_tool_call(event.item), raw=event)
        elif kind in TERMINAL_EVENTS:
            final = event.response
        elif kind == ERROR_EVENT:
            raise response_failure(event.code, event.message)

    if final is None:
        raise ProviderUnavailableError("The response stream ended before the response completed.", provider=PROVIDER_NAME)

    summary = parse_response(final, request)
    accumulator.model = summary.model
    accumulator.response_id = summary.response_id
    accumulator.finish_reason = summary.finish_reason
    accumulator.provider_content = summary.message.provider_content
    accumulator.logprobs = summary.logprobs
    yield accumulator.record_usage(summary.usage, raw=last_event)
    for citation in summary.citations:
        yield accumulator.citation(citation, raw=last_event)

    for stream_event in accumulator.finish(raw=last_event):
        if stream_event.type == "done" and stream_event.response is not None:
            # The accumulator has no notion of generated media; attach it to the final response.
            stream_event.response.media = summary.media
        yield stream_event
