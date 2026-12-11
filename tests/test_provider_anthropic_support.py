"""
Shared fixtures for the offline Anthropic provider tests.

The ``anthropic`` SDK is not required: a stand-in module with the SDK's error
classes is injected into ``sys.modules``, and the client is a MagicMock. No
test touches the network.
"""

import sys
import types
from typing import Any, Iterator, Optional
from unittest.mock import MagicMock, patch

import pytest

from core.llm_models.client_cache import clear_clients
from core.llm_models.providers.anthropic.provider import AnthropicProvider
from core.llm_models.providers.anthropic.request_builder import build_request_kwargs
from core.llm_models.request_resolver import resolve_request
from core.modules.base import Base

DEFAULT_MODEL = "claude-opus-5-5"
GET_CLIENT_PATH = "core.llm_models.providers.anthropic.provider.get_client"


class APIError(Exception):
    def __init__(self, message: str = "error", *, status_code: Optional[int] = None,
                 type: Optional[str] = None, headers: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.type = type
        self.response = types.SimpleNamespace(headers=headers or {})


class APIStatusError(APIError):
    pass


class APIConnectionError(APIError):
    pass


class APITimeoutError(APIConnectionError):
    pass


def make_fake_sdk() -> types.ModuleType:
    module = types.ModuleType("anthropic")
    module.APIError = APIError
    module.APIStatusError = APIStatusError
    module.APIConnectionError = APIConnectionError
    module.APITimeoutError = APITimeoutError
    module.Anthropic = MagicMock(name="Anthropic")
    return module


@pytest.fixture
def fake_sdk() -> Iterator[types.ModuleType]:
    module = make_fake_sdk()
    with patch.dict(sys.modules, {"anthropic": module}):
        yield module


@pytest.fixture
def client() -> MagicMock:
    return MagicMock(name="client")


@pytest.fixture
def provider(fake_sdk: types.ModuleType, client: MagicMock) -> Iterator[AnthropicProvider]:
    clear_clients()
    with patch(GET_CLIENT_PATH, return_value=client):
        yield AnthropicProvider(api_key="dummy", base=Base(model=DEFAULT_MODEL))
    clear_clients()


class Block(types.SimpleNamespace):
    """An SDK content block: attribute access plus ``to_dict``."""

    def to_dict(self) -> dict:
        return {key: value for key, value in vars(self).items() if value is not None}


def usage(input_tokens: int = 10, output_tokens: int = 5, cache_read: int = 0, cache_write: int = 0) -> Any:
    return types.SimpleNamespace(
        input_tokens=input_tokens, output_tokens=output_tokens,
        cache_read_input_tokens=cache_read, cache_creation_input_tokens=cache_write,
    )


def message(*blocks: Block, stop_reason: str = "end_turn", tokens: Any = None) -> Any:
    return types.SimpleNamespace(
        id="msg_1", model=DEFAULT_MODEL, content=list(blocks), stop_reason=stop_reason, usage=tokens or usage(),
    )


def text(value: str, citations: Optional[list] = None) -> Block:
    return Block(type="text", text=value, citations=citations)


def tool_use(name: str, arguments: dict, call_id: str = "toolu_1") -> Block:
    return Block(type="tool_use", id=call_id, name=name, input=arguments)


def build(model: str = DEFAULT_MODEL, prompt: str = "Hi", uploaded_file: Any = None, **settings: Any) -> dict:
    """SDK kwargs for a call, resolved exactly as the provider resolves them."""
    module = Base(model=model, prompt=prompt)
    request = resolve_request(module, uploaded_file, defaults=module, default_model=model, **settings)
    return build_request_kwargs(request)


def sent(client: MagicMock, api: str = "messages") -> dict:
    """kwargs of the last ``messages.create`` call."""
    return getattr(client, api).create.call_args.kwargs
