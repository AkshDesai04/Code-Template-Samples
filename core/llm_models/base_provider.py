"""
The contract every LLM provider implements.

A provider supplies three things: ``_generate`` and ``_stream`` (turn a
GenerationRequest into a normalised result) and ``translate_error``. Request
resolution, retries, tool execution, structured-output parsing, reasoning
extraction and cost tracking are handled here, once, for all of them.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import replace
from itertools import chain
from typing import Any, ClassVar, Iterator, List, Optional, Union

from core.llm_models.capabilities import Capability
from core.llm_models.errors import ContentFilterError, EmptyResponseError, LLMError
from core.llm_models.model_names import strip_provider_prefix
from core.llm_models.judge import JudgeResult  # noqa: F401  (re-exported for callers)
from core.llm_models.module_loader import prepare_module
from core.llm_models.provider_features import OptionalFeatures
from core.llm_models.reasoning import build_result, join_reasoning, split_think_tags
from core.llm_models.request_resolver import resolve_request
from core.llm_models.retry import call_with_retry
from core.llm_models.schemas import GenerationRequest, LLMResponse, MediaPart, Message, StreamEvent, TextPart, Usage
from core.llm_models.streaming import legacy_stream
from core.llm_models.structured import parse_structured
from core.llm_models.tool_loop import run_tool_loop
from core.llm_models.usage import record_usage
from core.modules.base import Base as BaseModule

BLOCKED_FINISH_REASONS: frozenset = frozenset({"content_filter", "refusal"})


class LLMProvider(OptionalFeatures, ABC):
    name: ClassVar[str] = "provider"
    capabilities: ClassVar[frozenset] = frozenset({Capability.CHAT})
    # True for providers serving open models that reason inline in <think> tags.
    inline_reasoning_tags: ClassVar[bool] = False

    prepare_module = staticmethod(prepare_module)

    def __init__(self, api_key: Optional[str], base_config: BaseModule):
        self.api_key = api_key
        self.base_config = base_config
        models = getattr(base_config, "models", None)
        # SDKs and the pricing table expect the bare id, without "provider/".
        self.model_name = strip_provider_prefix(base_config.model or (models[0] if models else "")) or None

    # ------------------------------------------------------------------
    # Implemented by each provider
    # ------------------------------------------------------------------

    @abstractmethod
    def _generate(self, request: GenerationRequest) -> LLMResponse:
        """Performs one non-streaming call. Raise SDK errors as-is."""

    @abstractmethod
    def _stream(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        """Yields events for one streaming call, ending with a ``done`` event."""

    @abstractmethod
    def translate_error(self, error: Exception) -> LLMError:
        """Maps an SDK exception onto the shared LLMError hierarchy."""

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def build_request(self, module: Any, uploaded_file: Any = None, **kwargs: Any) -> GenerationRequest:
        request = resolve_request(
            module, uploaded_file, defaults=self.base_config, default_model=self.model_name, **kwargs
        )
        request.model = strip_provider_prefix(request.model)
        return request

    def generate(self, module: Any, uploaded_file: Any = None, **kwargs: Any) -> LLMResponse:
        """Runs the call to completion, executing callable tools along the way."""
        return self.generate_request(self.build_request(module, uploaded_file, **kwargs))

    def stream(self, module: Any, uploaded_file: Any = None, **kwargs: Any) -> Iterator[StreamEvent]:
        """Streams the call as normalised events; the last one is ``done``."""
        return self.stream_request(self.build_request(module, uploaded_file, **kwargs))

    def model_response(self, module: Any, uploaded_file: Optional[Any] = None, **kwargs: Any) -> Any:
        """
        The original convenience call. Returns the parsed object when a
        structure was requested, otherwise the text; ``[value, reasoning]``
        when ``return_reasoning`` is set; a generator when streaming; and the
        full LLMResponse when the model answered with tool calls instead.
        """
        request = self.build_request(module, uploaded_file, **kwargs)
        if request.stream and request.structure is None:
            return legacy_stream(self.stream_request(request), request.return_reasoning)

        response = self.generate_request(request)
        if response.tool_calls and not response.text:
            return response
        value = response.parsed if response.parsed is not None else response.text
        return build_result(value, response.reasoning, request.return_reasoning)

    def generate_request(self, request: GenerationRequest) -> LLMResponse:
        return run_tool_loop(self._invoke, replace(request, stream=False))

    def stream_request(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        request = replace(request, stream=True)
        started = time.monotonic()

        def open_stream() -> tuple:
            events = self._stream(request)
            return next(events, None), events

        # Only opening the stream is retried: once output has been delivered
        # a retry would duplicate it.
        first, events = call_with_retry(
            open_stream, translate=self.translate_error,
            max_attempts=request.max_attempts, description=f"{self.name}/{request.model} stream",
        )
        return self._relay(first, events, request, started)

    def _invoke(self, request: GenerationRequest) -> LLMResponse:
        started = time.monotonic()
        response = call_with_retry(
            lambda: self._finalize(self._generate(request), request),
            translate=self.translate_error,
            max_attempts=request.max_attempts,
            description=f"{self.name}/{request.model}",
        )
        record_usage(request.module_name, request.model, response.usage, time.monotonic() - started)
        return response

    def _relay(self, first: Optional[StreamEvent], events: Iterator[StreamEvent],
               request: GenerationRequest, started: float) -> Iterator[StreamEvent]:
        usage = Usage()
        try:
            for event in chain([] if first is None else [first], events):
                usage = event.usage or usage
                yield self._observe(event, request)
        except LLMError:
            raise
        except Exception as error:
            raise self.translate_error(error) from error
        finally:
            # Runs on completion, on error and when the consumer disconnects.
            record_usage(request.module_name, request.model, usage, time.monotonic() - started)

    def _observe(self, event: StreamEvent, request: GenerationRequest) -> StreamEvent:
        if event.type == "done" and event.response is not None:
            self._finalize(event.response, request, strict=False)
        return event

    def _finalize(self, response: LLMResponse, request: GenerationRequest, strict: bool = True) -> LLMResponse:
        """Applies the provider-independent post-processing to a response."""
        response.provider = response.provider or self.name
        response.model = response.model or request.model

        if response.text and self.inline_reasoning_tags:
            response.text, inline_reasoning = split_think_tags(response.text)
            response.reasoning = join_reasoning([response.reasoning, inline_reasoning])

        if strict and response.is_empty and response.finish_reason != "pause":  # a paused turn may be empty
            if response.finish_reason in BLOCKED_FINISH_REASONS:
                raise ContentFilterError("The provider declined to produce a response.", provider=self.name)
            raise EmptyResponseError("The provider returned an empty response.", provider=self.name)

        if request.structure is not None and response.parsed is None and response.text and not response.tool_calls:
            try:
                response.parsed = parse_structured(response.text, request.structure, provider=self.name)
            except LLMError as error:
                # Truncated output fails the same way every time: do not pay to retry it.
                error.retryable = response.finish_reason != "length"
                if strict:
                    raise

        if response.message is None:
            content: list = ([TextPart(text=response.text)] if response.text else []) + list(response.tool_calls)
            response.message = Message(role="assistant", content=content, provider=self.name)
        return response

    # ------------------------------------------------------------------
    # Media & evaluation
    # ------------------------------------------------------------------

    def upload_media(self, file_bytes: bytes, mime_type: str) -> Any:
        """
        Prepares media for a later call. The default sends it inline; providers
        with a Files API override this when uploading is the better route.
        """
        return MediaPart.from_bytes(file_bytes, mime_type)

    def embed_content(self, text: Union[str, List[str]], model: Optional[str] = None, dimensions: Optional[int] = None,
                      task_type: Optional[str] = None, **kwargs: Any) -> Union[List[float], List[List[float]]]:
        raise self.unsupported(Capability.EMBEDDINGS)
