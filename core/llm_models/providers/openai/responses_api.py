"""
OpenAI over the Responses API: the calls themselves.
"""

import inspect
from dataclasses import replace
from functools import lru_cache
from typing import Any, Iterator

from core.llm_models.providers.openai.responses_builder import build_responses_kwargs
from core.llm_models.providers.openai.responses_handler import parse_response
from core.llm_models.providers.openai.responses_stream import stream_response
from core.llm_models.schemas import GenerationRequest, LLMResponse, StreamEvent


@lru_cache(maxsize=1)
def count_parameters() -> frozenset:
    """The subset of request parameters the token-counting endpoint accepts."""
    from openai.resources.responses.input_tokens import InputTokens

    return frozenset(inspect.signature(InputTokens.count).parameters)


def generate(client: Any, request: GenerationRequest) -> LLMResponse:
    return parse_response(client.responses.create(**build_responses_kwargs(request)), request)


def open_stream(client: Any, request: GenerationRequest) -> Any:
    """Sends the request; any rejection surfaces here, before events flow."""
    return client.responses.create(**build_responses_kwargs(request))


def stream_events(events: Any, request: GenerationRequest) -> Iterator[StreamEvent]:
    return stream_response(events, request)


def count_tokens(client: Any, request: GenerationRequest) -> int:
    # Output-side settings (max_output_tokens, sampling, metadata) do not
    # change the input count and are rejected by this endpoint.
    kwargs = build_responses_kwargs(replace(request, stream=False))
    accepted = count_parameters()
    result = client.responses.input_tokens.count(**{name: value for name, value in kwargs.items() if name in accepted})
    return result.input_tokens
