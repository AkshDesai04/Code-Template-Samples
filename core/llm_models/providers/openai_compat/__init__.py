"""
Shared Chat Completions implementation for OpenAI-protocol servers
(OpenAI itself, vLLM, Perplexity).
"""

from core.llm_models.providers.openai_compat.client import build_client, embed, translate_openai_error
from core.llm_models.providers.openai_compat.dialect import ALL_MEDIA, ChatDialect
from core.llm_models.providers.openai_compat.messages import build_messages
from core.llm_models.providers.openai_compat.request_builder import build_chat_kwargs, response_format_for
from core.llm_models.providers.openai_compat.response_handler import (
    parse_arguments,
    parse_completion,
    parse_usage,
    stream_completion,
)

__all__ = [
    "ALL_MEDIA",
    "ChatDialect",
    "build_chat_kwargs",
    "build_client",
    "build_messages",
    "embed",
    "parse_arguments",
    "parse_completion",
    "parse_usage",
    "response_format_for",
    "stream_completion",
    "translate_openai_error",
]
