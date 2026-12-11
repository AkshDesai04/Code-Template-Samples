"""
The Anthropic (Claude) provider.

A thin adapter: requests are built in ``request_builder``, responses parsed in
``response_handler`` / ``stream_handler``, errors mapped in
``error_translation``. Retries, tool execution, structured-output parsing and
cost tracking are done once in LLMProvider, so the SDK client is created with
its own retries switched off.

Targets ``anthropic`` 2.x, which sends API version 2026-10-21. The SDK is
imported lazily so this package imports (and tests run) without it.
"""

from typing import Any, Callable, Iterator, List, Optional, TypeVar

from utils.env import get_secret
from core.llm_models.base_provider import LLMProvider
from core.llm_models.capabilities import Capability
from core.llm_models.client_cache import fingerprint, get_client
from core.llm_models.errors import LLMError
from core.llm_models.providers.anthropic import resources
from core.llm_models.providers.anthropic.error_translation import translate_error
from core.llm_models.providers.anthropic.media_handler import PROVIDER_NAME
from core.llm_models.providers.anthropic.request_builder import build_request_kwargs
from core.llm_models.providers.anthropic.response_handler import parse_message
from core.llm_models.providers.anthropic.stream_handler import stream_events
from core.llm_models.timeouts import client_timeout_seconds
from core.llm_models.schemas import FileReference, GenerationRequest, LLMResponse, ModelInfo, StreamEvent
from core.modules.base import Base as BaseModule

API_KEY_SECRET: str = "ANTHROPIC_KEY"
# The single retry layer lives in core.llm_models.retry.
SDK_MAX_RETRIES: int = 0

SDK_MISSING_MESSAGE: str = "The Anthropic provider needs the 'anthropic' package (2.x): pip install 'anthropic>=2,<3'."

T = TypeVar("T")


class AnthropicProvider(LLMProvider):
    name = PROVIDER_NAME
    capabilities = frozenset({
        Capability.CHAT,
        Capability.STREAMING,
        Capability.STRUCTURED_OUTPUT,
        Capability.TOOLS,
        Capability.NATIVE_TOOLS,
        Capability.REASONING,
        Capability.PROMPT_CACHING,
        Capability.CITATIONS,
        Capability.VISION,
        Capability.DOCUMENT_INPUT,
        # Not native: video is sampled into image frames locally, like OpenAI and Ollama.
        Capability.VIDEO_INPUT,
        Capability.TOKEN_COUNTING,
        Capability.MODEL_LISTING,
        Capability.FILES,
    })

    def __init__(self, api_key: Optional[str], base: BaseModule):
        super().__init__(api_key or get_secret(API_KEY_SECRET, raise_error=False), base)

    @property
    def client(self) -> Any:
        return get_client(self.name, fingerprint(self.api_key), self._create_client)

    def _create_client(self) -> Any:
        try:
            import anthropic
        except ImportError as error:
            # Not retryable, and raised as an LLMError so the retry layer does
            # not try to translate it through the SDK that is missing.
            raise LLMError(SDK_MISSING_MESSAGE, provider=self.name) from error

        # Without a key the SDK resolves its own credentials (env, profile).
        credentials = {"api_key": self.api_key} if self.api_key else {}
        # The shared timeout bounds every call; a module's own timeout overrides it per request.
        return anthropic.Anthropic(max_retries=SDK_MAX_RETRIES, timeout=client_timeout_seconds(), **credentials)

    def _messages(self, request: GenerationRequest, kwargs: dict) -> Any:
        client = self.client if request.timeout is None else self.client.with_options(timeout=request.timeout)
        return resources.messages_api(client, kwargs)

    # -- Generation -----------------------------------------------------

    def _generate(self, request: GenerationRequest) -> LLMResponse:
        kwargs = build_request_kwargs(request)
        return parse_message(self._messages(request, kwargs).create(**kwargs))

    def _stream(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        kwargs = build_request_kwargs(request)
        return stream_events(self._messages(request, kwargs).stream(**kwargs), kwargs["model"])

    def translate_error(self, error: Exception) -> LLMError:
        return translate_error(error)

    # -- Optional features ----------------------------------------------
    # These bypass the retry layer, so their errors are translated here to
    # give callers the same LLMError types as generation.

    def _translated(self, operation: Callable[[], T]) -> T:
        try:
            return operation()
        except LLMError:
            raise
        except Exception as error:
            raise self.translate_error(error) from error

    def _count_tokens(self, request: GenerationRequest) -> int:
        return self._translated(lambda: resources.count_tokens(self.client, build_request_kwargs(request)))

    def list_models(self) -> List[ModelInfo]:
        return self._translated(lambda: resources.list_models(self.client))

    def upload_file(self, file_bytes: bytes, mime_type: str, name: str | None = None) -> FileReference:
        return self._translated(lambda: resources.upload_file(self.client, file_bytes, mime_type, name))

    def delete_file(self, file_id: str) -> None:
        self._translated(lambda: resources.delete_file(self.client, file_id))
