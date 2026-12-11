"""
Streaming support shared by every provider.

A provider's stream handler feeds SDK chunks into a StreamAccumulator, which
emits normalised StreamEvents and, at the end, the assembled LLMResponse. That
keeps the "what did the whole stream amount to" bookkeeping out of five
different response handlers.
"""

from typing import Any, Iterator, Optional

from core.llm_models.reasoning import ThinkTagStreamSplitter
from core.llm_models.schemas.content import Message, TextPart, ToolCall
from core.llm_models.schemas.results import Citation, FinishReason, LLMResponse, StreamEvent, Usage


class StreamAccumulator:
    """
    Collects stream deltas and builds the final response.

    Pass ``split_think_tags=True`` for open models that write their reasoning
    inline as ``<think>...</think>``; the tags are then routed to reasoning
    events even when a tag is split across two chunks.
    """

    def __init__(self, *, provider: str, model: str, split_think_tags: bool = False):
        self.provider = provider
        self.model = model
        self.usage = Usage()
        self.finish_reason: FinishReason = "stop"
        self.response_id: Optional[str] = None
        self.provider_content: Any = None
        self.logprobs: Any = None
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._tool_calls: list[ToolCall] = []
        self._citations: list[Citation] = []
        self._splitter = ThinkTagStreamSplitter() if split_think_tags else None

    def text(self, delta: Optional[str], raw: Any = None) -> Iterator[StreamEvent]:
        """Yields the events produced by a text delta (possibly none)."""
        if not delta:
            return
        if self._splitter is None:
            yield self._emit_text(delta, raw)
            return
        content, thought = self._splitter.feed(delta)
        yield from self._emit_split(content, thought, raw)

    def reasoning(self, delta: Optional[str], raw: Any = None) -> Iterator[StreamEvent]:
        if delta:
            yield self._emit_reasoning(delta, raw)

    def tool_call(self, call: ToolCall, raw: Any = None) -> StreamEvent:
        """Records a fully assembled tool call."""
        self._tool_calls.append(call)
        self.finish_reason = "tool_calls"
        return StreamEvent(type="tool_call", tool_call=call, raw=raw)

    def citation(self, citation: Citation, raw: Any = None) -> StreamEvent:
        self._citations.append(citation)
        return StreamEvent(type="citation", citation=citation, raw=raw)

    def record_usage(self, usage: Usage, raw: Any = None) -> StreamEvent:
        """Records the latest usage totals (providers report them cumulatively)."""
        self.usage = usage
        return StreamEvent(type="usage", usage=usage, raw=raw)

    def finish(self, raw: Any = None) -> Iterator[StreamEvent]:
        """Flushes any held-back text and yields the terminal ``done`` event."""
        if self._splitter is not None:
            content, thought = self._splitter.flush()
            yield from self._emit_split(content, thought, raw)
        yield StreamEvent(type="done", response=self.build_response(), usage=self.usage, raw=raw)

    def build_response(self) -> LLMResponse:
        text = "".join(self._text)
        content: list[Any] = [TextPart(text=text)] if text else []
        content.extend(self._tool_calls)
        return LLMResponse(
            text=text,
            reasoning="".join(self._reasoning).strip() or None,
            tool_calls=list(self._tool_calls),
            citations=list(self._citations),
            logprobs=self.logprobs,
            usage=self.usage,
            finish_reason=self.finish_reason,
            model=self.model,
            provider=self.provider,
            response_id=self.response_id,
            message=Message(
                role="assistant",
                content=content,
                provider=self.provider,
                provider_content=self.provider_content,
            ),
        )

    def _emit_text(self, delta: str, raw: Any) -> StreamEvent:
        self._text.append(delta)
        return StreamEvent(type="text", text=delta, raw=raw)

    def _emit_reasoning(self, delta: str, raw: Any) -> StreamEvent:
        self._reasoning.append(delta)
        return StreamEvent(type="reasoning", text=delta, raw=raw)

    def _emit_split(self, content: str, thought: str, raw: Any) -> Iterator[StreamEvent]:
        if thought:
            yield self._emit_reasoning(thought, raw)
        if content:
            yield self._emit_text(content, raw)


def legacy_stream(events: Iterator[StreamEvent], return_reasoning: bool) -> Iterator[Any]:
    """
    Adapts normalised events to the shape ``model_response(stream=True)`` has
    always returned: ``[text, reasoning]`` deltas when reasoning was requested,
    otherwise the provider's own SDK chunks, each yielded once.
    """
    last_raw: Any = None
    for event in events:
        if return_reasoning:
            if event.type == "text":
                yield [event.text, ""]
            elif event.type == "reasoning":
                yield ["", event.text]
        elif event.raw is not None and event.raw is not last_raw:
            last_raw = event.raw
            yield event.raw
