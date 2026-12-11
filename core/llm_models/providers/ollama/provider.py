"""
Ollama provider: local models and Ollama Cloud behind the neutral contract.
"""

from typing import Any, Iterator, List, Optional, Union

from utils.logging import get_logger
from core.llm_models.base_provider import LLMProvider
from core.llm_models.capabilities import Capability
from core.llm_models.client_cache import fingerprint, get_client
from core.llm_models.errors import LLMError
from core.llm_models.model_names import strip_provider_prefix
from core.llm_models.providers.ollama import models
from core.llm_models.providers.ollama.config import (
    PROVIDER_NAME, load_sdk, resolve_api_key, resolve_host,
)
from core.llm_models.providers.ollama.error_map import translate_error
from core.llm_models.providers.ollama.request_builder import build_chat_args
from core.llm_models.providers.ollama.response_handler import parse_response, stream_events
from core.llm_models.retry import call_with_retry
from core.llm_models.schemas import GenerationRequest, LLMResponse, ModelInfo, StreamEvent
from core.llm_models.timeouts import client_timeout_seconds
from core.modules.base import Base as BaseModule

logger = get_logger("OllamaProvider")

AUTHORIZATION_HEADER: str = "Authorization"


class OllamaProvider(LLMProvider):
    name = PROVIDER_NAME
    inline_reasoning_tags = True
    # Documents and video are supported by converting them to text and frames locally.
    capabilities = frozenset({
        Capability.CHAT, Capability.STREAMING, Capability.STRUCTURED_OUTPUT, Capability.TOOLS,
        Capability.NATIVE_TOOLS, Capability.REASONING, Capability.LOGPROBS, Capability.VISION,
        Capability.DOCUMENT_INPUT, Capability.VIDEO_INPUT, Capability.EMBEDDINGS, Capability.MODEL_LISTING,
    })

    def __init__(self, api_key: Optional[str], base: BaseModule):
        super().__init__(resolve_api_key(api_key), base)
        self.host = resolve_host()
        self.client = get_client(PROVIDER_NAME, fingerprint(self.host, self.api_key), self._create_client)

    def _create_client(self) -> Any:
        sdk = load_sdk()
        # A bearer token is how Ollama Cloud and authenticating reverse proxies expect to be called.
        headers = {AUTHORIZATION_HEADER: f"Bearer {self.api_key}"} if self.api_key else None
        # The SDK's default is no timeout at all; this bounds every call (chat,
        # embeddings, listings, pulls). It is passed through to httpx.Client.
        return sdk.Client(host=self.host, headers=headers, timeout=client_timeout_seconds())

    def _generate(self, request: GenerationRequest) -> LLMResponse:
        arguments = build_chat_args(request)
        response = models.with_auto_pull(self.client, request.model, lambda: self.client.chat(**arguments))
        return parse_response(response, request.model)

    def _stream(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        chunks = models.open_chat_stream(self.client, build_chat_args(request))
        yield from stream_events(chunks, request.model)

    def translate_error(self, error: Exception) -> LLMError:
        return translate_error(error, self.host)

    def embed_content(self, text: Union[str, List[str]], model: Optional[str] = None, dimensions: Optional[int] = None,
                      task_type: Optional[str] = None, **kwargs: Any) -> Union[List[float], List[List[float]]]:
        """``dimensions`` truncates the vectors on models that support it; Ollama has no ``task_type``."""
        if task_type is not None:
            logger.debug("Ollama embeddings have no task_type; ignoring it.")
        texts = [text] if isinstance(text, str) else list(text)
        target = strip_provider_prefix(model or self.model_name)
        vectors = call_with_retry(
            lambda: models.embed(self.client, target, texts, dimensions=dimensions, **kwargs),
            translate=self.translate_error, description=f"{PROVIDER_NAME}/{target} embed",
        )
        return vectors[0] if isinstance(text, str) else vectors

    def list_models(self) -> List[ModelInfo]:
        return self._translated(lambda: models.list_models(self.client))

    def running_models(self) -> List[ModelInfo]:
        return self._translated(lambda: models.running_models(self.client))

    def pull_model(self, name: str) -> str:
        """Explicit operator action, so it works regardless of OLLAMA_AUTO_PULL."""
        return self._translated(lambda: models.pull_model(self.client, name))

    def _translated(self, operation: Any) -> Any:
        try:
            return operation()
        except LLMError:
            raise
        except Exception as error:
            raise self.translate_error(error) from error
