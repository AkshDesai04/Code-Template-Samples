"""
Shared helpers for the API tests (holds no tests itself).

The LLM core is replaced through the ``get_llm`` dependency, so no provider is
imported and nothing leaves the process.
"""

from typing import Any, Callable, Iterator
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from api.services.llm import get_llm
from core.llm_models.schemas import LLMResponse, StreamEvent, Usage
from core.modules.base import Base

API_KEY: str = "test-key-0123456789abcdefghij"
OTHER_KEY: str = "test-key-zyxwvutsrqponmlkjihg"
AUTH: dict[str, str] = {"Authorization": f"Bearer {API_KEY}"}
DEFAULT_ALLOWED: list[str] = ["openai/*", "anthropic/*", "gemini/*"]


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "environment": "development",
        "api_keys": f"{API_KEY},{OTHER_KEY}",
        "allowed_models": DEFAULT_ALLOWED,
        "rate_limit_per_minute": 1000,
        "default_model": "openai/gpt-4o-mini",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class FakeLLM:
    """Records every module it receives and answers from canned results."""

    def __init__(self) -> None:
        self.modules: list[Base] = []
        self.response: LLMResponse | Exception = LLMResponse(text="hello", model="gpt-4o-mini", provider="openai")
        self.events: Callable[[], Iterator[StreamEvent]] = lambda: iter([])
        self.tokens = 7
        self.vectors: Any = [[0.1, 0.2]]
        self.provider_mock = MagicMock()
        self.embed_options: dict[str, Any] = {}
        self.provider_calls: list[tuple[str, Base]] = []

    def _record(self, module: Base) -> None:
        self.modules.append(module)

    def generate(self, module: Base) -> LLMResponse:
        self._record(module)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def stream(self, module: Base) -> Iterator[StreamEvent]:
        self._record(module)
        return self.events()

    def count_tokens(self, module: Base) -> int:
        self._record(module)
        return self.tokens

    def embed(self, inputs: Any, module: Base, **options: Any) -> Any:
        self._record(module)
        self.embed_options = options
        return self.vectors

    def provider(self, provider_key: str, module: Base) -> Any:
        self.provider_calls.append((provider_key, module))
        return self.provider_mock


def make_client(settings: Settings | None = None, llm: FakeLLM | None = None) -> tuple[TestClient, FakeLLM]:
    app = create_app(settings or make_settings())
    fake = llm or FakeLLM()
    app.dependency_overrides[get_llm] = lambda: fake
    return TestClient(app, raise_server_exceptions=False), fake


def text_events(*chunks: str) -> list[StreamEvent]:
    events = [StreamEvent(type="text", text=chunk) for chunk in chunks]
    usage = Usage(input_tokens=3, output_tokens=len(chunks))
    response = LLMResponse(text="".join(chunks), usage=usage, model="gpt-4o-mini", provider="openai")
    return events + [StreamEvent(type="usage", usage=usage), StreamEvent(type="done", response=response, usage=usage)]
