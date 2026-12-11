"""
Shared pytest configuration.

Two guarantees live here:

* Live tests (``tests/test_live_*.py``) call paid APIs. They are skipped unless
  ``RUN_LIVE_TESTS=1`` is set, so a plain ``pytest`` can never spend money.
* Unit tests never wait on real backoff delays.
"""

import os
from typing import Iterator, List

import pytest

from core.llm_models.base_provider import LLMProvider
from core.llm_models.client_cache import clear_clients
from core.llm_models.errors import LLMError, ProviderUnavailableError
from core.llm_models.schemas import GenerationRequest, LLMResponse, StreamEvent, Usage
from core.llm_models.streaming import StreamAccumulator

LIVE_TEST_PREFIX: str = "test_live_"
RUN_LIVE_ENV: str = "RUN_LIVE_TESTS"


def pytest_collection_modifyitems(config: pytest.Config, items: List[pytest.Item]) -> None:
    run_live = os.getenv(RUN_LIVE_ENV) == "1"
    skip_live = pytest.mark.skip(reason=f"Live test: calls a paid API. Set {RUN_LIVE_ENV}=1 to run.")
    for item in items:
        if item.path.name.startswith(LIVE_TEST_PREFIX):
            item.add_marker(pytest.mark.live)
            if not run_live:
                item.add_marker(skip_live)


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    # Patch the delay, not time.sleep: the time module is shared process-wide.
    monkeypatch.setattr("core.llm_models.retry.backoff_delay", lambda attempt, retry_after=None: 0.0)


@pytest.fixture(autouse=True)
def _fresh_client_cache() -> Iterator[None]:
    """SDK clients are cached process-wide; tests must not see each other's mocks."""
    clear_clients()
    yield
    clear_clients()


class ScriptedProvider(LLMProvider):
    """
    A provider that replays scripted results instead of calling an API.

    ``script`` items are returned (LLMResponse) or raised (Exception) in order,
    one per ``_generate`` call; every request is recorded in ``requests``.
    """

    name = "scripted"
    inline_reasoning_tags = True

    def __init__(self, script: list, base):
        super().__init__(None, base)
        self.script = list(script)
        self.requests: List[GenerationRequest] = []

    def _next(self, request: GenerationRequest):
        self.requests.append(request)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def _generate(self, request: GenerationRequest) -> LLMResponse:
        return self._next(request)

    def _stream(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        chunks = self._next(request)
        accumulator = StreamAccumulator(provider=self.name, model=request.model)
        for chunk in chunks:
            yield from accumulator.text(chunk, raw=chunk)
        yield accumulator.record_usage(Usage(input_tokens=3, output_tokens=len(chunks)))
        yield from accumulator.finish()

    def translate_error(self, error: Exception) -> LLMError:
        return ProviderUnavailableError(str(error), provider=self.name)


@pytest.fixture
def scripted_provider():
    """Factory: ``scripted_provider(script, module)`` -> ScriptedProvider."""
    return ScriptedProvider
