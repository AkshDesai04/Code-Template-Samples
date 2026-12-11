"""Shared fixtures and builders for the offline Ollama provider tests."""

from typing import Any, Iterator
from unittest.mock import MagicMock, patch

import ollama
import pytest

from core.llm_models.client_cache import clear_clients
from core.llm_models.providers.ollama.provider import OllamaProvider
from core.modules.base import Base

CONFIG_PATH = "core.llm_models.providers.ollama.config.get_secret"


@pytest.fixture
def secrets() -> Iterator[dict]:
    """Mutable secret store; tests set keys like OLLAMA_AUTO_PULL before building a provider."""
    store: dict = {}
    with patch(CONFIG_PATH, side_effect=lambda key, raise_error=True: store.get(key)):
        yield store


@pytest.fixture
def client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def provider(secrets: dict, client: MagicMock) -> Iterator[OllamaProvider]:
    clear_clients()
    with patch("core.llm_models.providers.ollama.provider.get_client", return_value=client):
        yield OllamaProvider(api_key=None, base=Base(model="llama3"))
    clear_clients()


def chat_response(content: str = "", *, thinking: str = None, tool_calls: list = None, done: bool = True,
                  done_reason: str = "stop", prompt: int = 3, output: int = 5) -> ollama.ChatResponse:
    calls = [
        ollama.Message.ToolCall(function=ollama.Message.ToolCall.Function(name=name, arguments=arguments))
        for name, arguments in (tool_calls or [])
    ]
    return ollama.ChatResponse(
        model="llama3", done=done, done_reason=done_reason if done else None,
        prompt_eval_count=prompt if done else None, eval_count=output if done else None,
        message=ollama.Message(role="assistant", content=content, thinking=thinking, tool_calls=calls or None),
    )


def sent(client: MagicMock) -> Any:
    """Keyword arguments of the most recent chat call."""
    return client.chat.call_args.kwargs
