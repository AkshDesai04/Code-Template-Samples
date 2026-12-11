"""
Turns a validated request into the ``Base`` prompt module the core expects.

A fresh module is built per request and only from fields this layer chose to
expose. Server-owned settings (timeout, retry count, the fallback chain) are
always set here explicitly, so neither the client nor ``Base``'s own defaults
(its built-in Gemini fallback list, for one) decide them.
"""

from typing import Any

from api.config import Settings
from api.errors import ApiError
from api.schemas.chat import ChatRequest
from api.security.urls import iter_strings, looks_like_url
from api.services.policy import (
    capped_max_tokens, check_count, check_native_tools, check_provider_options, resolve_model_chain,
)
from core.llm_models.schemas import MediaPart, Message, TextPart, ToolChoice, ToolDefinition
from core.modules.base import Base

JSON_MIME_TYPE: str = "application/json"
# Providers that run inside the deployment's own network: a URL handed to them
# is fetched from there, where a literal-host check cannot stop DNS rebinding
# or redirects to internal services.
SELF_HOSTED_PROVIDERS: frozenset[str] = frozenset({"ollama", "vllm"})
REMOTE_MEDIA_DISABLED: str = "Remote media URLs are disabled on this server; send base64 data."
REMOTE_MEDIA_SELF_HOSTED: str = "Remote media URLs cannot be sent to self-hosted models; send base64 data."


class ApiChatModule(Base):
    """A named subclass so cost tracking and logs attribute calls to the HTTP layer."""


def _has_remote_reference(request: ChatRequest) -> bool:
    """
    Any URL the provider would fetch: a media ``url``, a ``file_id`` that is a
    URL (Gemini sends it as ``file_uri``), or a URL in replayed provider_content.
    """
    for message in request.messages:
        for part in message.media():
            if part.url is not None or (part.file_id is not None and looks_like_url(part.file_id)):
                return True
        if any(looks_like_url(text) for text in iter_strings(message.provider_content)):
            return True
    return False


def _check_remote_media(request: ChatRequest, chain: list[str], settings: Settings) -> None:
    if not _has_remote_reference(request):
        return
    if not settings.allow_remote_media_urls:
        raise ApiError(403, "feature_disabled", REMOTE_MEDIA_DISABLED)
    if any(model.partition("/")[0] in SELF_HOSTED_PROVIDERS for model in chain):
        raise ApiError(403, "feature_disabled", REMOTE_MEDIA_SELF_HOSTED)


def _response_shape(response_format: Any) -> dict[str, Any]:
    if isinstance(response_format, dict):
        return {"structure": response_format}
    if response_format == "json":
        return {"response_mime_type": JSON_MIME_TYPE}
    return {}


def _tool_choice(choice: Any) -> ToolChoice | None:
    if choice is None:
        return None
    if isinstance(choice, str):
        return ToolChoice(mode=choice)
    return ToolChoice(mode=choice.mode, name=choice.name)


def _attach(messages: list[Message], prompt: str | None, attachments: list[MediaPart]) -> tuple[list[Message], str | None]:
    """
    Puts uploaded files on the final user turn: a new turn with the prompt when
    one is given, otherwise the last user message of the history.
    """
    if not attachments:
        return messages, prompt
    if prompt:
        return [*messages, Message(role="user", content=[*attachments, TextPart(text=prompt)])], None
    if messages and messages[-1].role == "user":
        last = messages[-1]
        return [*messages[:-1], last.model_copy(update={"content": [*attachments, *last.parts]})], None
    return [*messages, Message(role="user", content=list(attachments))], None


def build_chat_module(request: ChatRequest, settings: Settings,
                      attachments: list[MediaPart] | None = None) -> ApiChatModule:
    chain = resolve_model_chain(request.model, request.models, settings)
    check_count("messages", len(request.messages), settings.max_messages)
    check_count("tools", len(request.tools) + len(request.native_tools), settings.max_tools)
    check_count("candidates", request.candidate_count or 1, settings.max_candidate_count)
    _check_remote_media(request, chain, settings)
    native_tools = check_native_tools(request.native_tools, settings)
    provider_options = check_provider_options(request.provider_options, settings)

    messages, prompt = _attach([message.to_core() for message in request.messages], request.prompt, attachments or [])
    tools: list[Any] = [ToolDefinition(**tool.model_dump()) for tool in request.tools] + list(native_tools)

    return ApiChatModule(
        model=chain[0],
        models=chain[1:],
        prompt=prompt,
        system_prompt=request.system_prompt,
        messages=messages or None,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        max_tokens=capped_max_tokens(request.max_tokens, settings),
        stop_sequences=request.stop,
        seed=request.seed,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
        candidate_count=request.candidate_count or 1,
        reasoning_budget=request.reasoning,
        return_reasoning=request.return_reasoning,
        tools=tools or None,
        tool_choice=_tool_choice(request.tool_choice),
        parallel_tool_calls=request.parallel_tool_calls,
        cache_prompt=request.cache_prompt,
        stream=request.stream,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_attempts,
        provider_options=provider_options,
        **_response_shape(request.response_format),
    )


def build_model_module(model: str, settings: Settings) -> ApiChatModule:
    """A module that only names one model, for embeddings, images and speech."""
    chain = resolve_model_chain(model, None, settings)
    return ApiChatModule(model=chain[0], models=[], timeout=settings.llm_timeout_seconds,
                         max_retries=settings.llm_max_attempts)
