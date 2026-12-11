"""Shared fixtures and response builders for the offline vLLM and Perplexity tests."""

from types import SimpleNamespace
from typing import Any, Iterator, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from core.llm_models.providers.vllm.provider import VLLMProvider
from core.modules.base import Base


def completion(content: str = "", *, reasoning_content: Optional[str] = None, tool_calls: Optional[list] = None,
               finish_reason: str = "stop", prompt: int = 3, output: int = 5, **extra: Any) -> SimpleNamespace:
    calls = [
        SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=name, arguments=arguments))
        for i, (name, arguments) in enumerate(tool_calls or [])
    ]
    message = SimpleNamespace(content=content, reasoning_content=reasoning_content, tool_calls=calls, refusal=None)
    return SimpleNamespace(
        id="cmpl-1", model="served-model", choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=output), **extra,
    )


def chunk(content: Optional[str] = None, *, reasoning_content: Optional[str] = None, finish_reason: Optional[str] = None,
          usage: Any = None, **extra: Any) -> SimpleNamespace:
    delta = SimpleNamespace(content=content, reasoning_content=reasoning_content, tool_calls=None)
    choices = [SimpleNamespace(delta=delta, finish_reason=finish_reason)] if usage is None else []
    return SimpleNamespace(id="cmpl-1", choices=choices, usage=usage, **extra)


def sent(client: MagicMock) -> dict:
    """Keyword arguments of the most recent chat completion call."""
    return client.chat.completions.create.call_args.kwargs


def run(provider: Any, **fields: Any) -> Any:
    return provider.generate(Base(**{"prompt": "hi", "max_retries": 1, **fields}), model="m")


@pytest.fixture
def secrets() -> Iterator[dict]:
    store: dict = {}
    with patch("core.llm_models.providers.vllm.config.get_secret", side_effect=lambda key, raise_error=True: store.get(key)):
        yield store


@pytest.fixture
def client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def provider(secrets: dict, client: MagicMock) -> Iterator[VLLMProvider]:
    with patch("core.llm_models.providers.vllm.provider.build_client", return_value=client):
        yield VLLMProvider(api_key=None, base=Base(model="m"))


def texts(events: List[Any], kind: str) -> str:
    return "".join(event.text for event in events if event.type == kind)
