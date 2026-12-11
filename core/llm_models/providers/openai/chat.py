"""
OpenAI over Chat Completions, through the shared openai_compat implementation.
"""

from typing import Any, Iterator

from core.llm_models.providers.openai.client import PROVIDER_NAME
from core.llm_models.providers.openai.structured_formats import chat_response_format, strict_schema
from core.llm_models.providers.openai_compat import ChatDialect, build_chat_kwargs, parse_completion, stream_completion
from core.llm_models.schemas import GenerationRequest, LLMResponse, StreamEvent
from core.llm_models.structured import is_model_class

RESPONSE_FORMAT_FIELD: str = "response_format"

# Video is not accepted natively; openai_compat samples it into frames.
DIALECT: ChatDialect = ChatDialect(
    provider=PROVIDER_NAME,
    max_tokens_field="max_completion_tokens",
    supported_media=frozenset({"image", "audio", "document"}),
    supports_reasoning_effort=True,
)


def build_kwargs(request: GenerationRequest) -> dict:
    kwargs = build_chat_kwargs(request, DIALECT)
    # openai_compat sends schemas non-strict for servers without strict mode;
    # OpenAI has it, so use it wherever the schema allows. Options still win.
    response_format = chat_response_format(request)
    if response_format is not None and RESPONSE_FORMAT_FIELD not in request.options:
        kwargs[RESPONSE_FORMAT_FIELD] = response_format
    return kwargs


def can_use_parse_helper(request: GenerationRequest, kwargs: dict) -> bool:
    """
    The SDK's ``parse`` helper converts and validates a Pydantic class itself,
    but it refuses non-strict or non-function tools and cannot stream.
    """
    if request.stream or not is_model_class(request.structure) or strict_schema(request.structure) is None:
        return False
    if RESPONSE_FORMAT_FIELD in request.options:
        return False
    return all(
        tool.get("type") == "function" and tool.get("function", {}).get("strict") is True
        for tool in kwargs.get("tools", [])
    )


def generate(client: Any, request: GenerationRequest) -> LLMResponse:
    kwargs = build_kwargs(request)
    if can_use_parse_helper(request, kwargs):
        kwargs[RESPONSE_FORMAT_FIELD] = request.structure
        completion = client.chat.completions.parse(**kwargs)
    else:
        completion = client.chat.completions.create(**kwargs)
    return parse_completion(completion, request, DIALECT)


def open_stream(client: Any, request: GenerationRequest) -> Any:
    """Sends the request; any rejection surfaces here, before events flow."""
    return client.chat.completions.create(**build_kwargs(request))


def stream_events(chunks: Any, request: GenerationRequest) -> Iterator[StreamEvent]:
    return stream_completion(chunks, request, DIALECT)
