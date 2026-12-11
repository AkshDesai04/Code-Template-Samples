"""
Perplexity provider: web-grounded Sonar models behind the neutral contract.

Citations come back on ``LLMResponse.citations``. Embeddings are unsupported.
"""

from typing import Iterator, Optional

from core.llm_models.base_provider import LLMProvider
from core.llm_models.capabilities import Capability
from core.llm_models.errors import LLMError
from core.llm_models.providers.openai_compat import build_client, parse_completion, stream_completion, translate_openai_error
from core.llm_models.providers.perplexity.request_builder import PERPLEXITY_DIALECT, PROVIDER_NAME, build_kwargs
from core.llm_models.schemas import GenerationRequest, LLMResponse, StreamEvent
from core.modules.base import Base as BaseModule
from utils.env import get_secret

PERPLEXITY_BASE_URL: str = "https://api.perplexity.ai"


class PerplexityProvider(LLMProvider):
    name = PROVIDER_NAME
    inline_reasoning_tags = True
    # Documents are converted to text locally; the API takes no tools.
    capabilities = frozenset({
        Capability.CHAT, Capability.STREAMING, Capability.STRUCTURED_OUTPUT, Capability.REASONING,
        # Documents and video work through local conversion to text and frames.
        Capability.CITATIONS, Capability.VISION, Capability.DOCUMENT_INPUT, Capability.VIDEO_INPUT,
    })

    def __init__(self, api_key: Optional[str], base: BaseModule):
        super().__init__(api_key or get_secret("PERPLEXITY_KEY", raise_error=False), base)
        self.client = build_client(PROVIDER_NAME, self.api_key, PERPLEXITY_BASE_URL)

    def _generate(self, request: GenerationRequest) -> LLMResponse:
        completion = self.client.chat.completions.create(**build_kwargs(request))
        return parse_completion(completion, request, PERPLEXITY_DIALECT)

    def _stream(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        chunks = self.client.chat.completions.create(**build_kwargs(request))
        yield from stream_completion(chunks, request, PERPLEXITY_DIALECT)

    def translate_error(self, error: Exception) -> LLMError:
        return translate_openai_error(error, PROVIDER_NAME)
