"""
The one seam between the HTTP layer and the LLM core.

Routers depend on ``get_llm`` instead of importing the router singleton, so a
test (or an app embedding this API) can override a single dependency. Concrete
provider classes are only imported when a request first needs them, through
the registry.
"""

from typing import Any, Iterator

from core.llm_models.base_provider import LLMProvider
from core.llm_models.model_names import split_model_name
from core.llm_models.registry import get_provider_class
from core.llm_models.router import router
from core.llm_models.schemas import LLMResponse, StreamEvent
from core.modules.base import Base


class LLMGateway:
    def generate(self, module: Base) -> LLMResponse:
        return router.generate(module)

    def stream(self, module: Base) -> Iterator[StreamEvent]:
        return router.stream(module)

    def count_tokens(self, module: Base) -> int:
        return router.count_tokens(module)

    def embed(self, inputs: str | list[str], module: Base, **options: Any) -> list[float] | list[list[float]]:
        # The allow-listed model is named explicitly (the router strips its
        # prefix) so the adapter cannot fall back to a model of its own.
        return router.embed_content(inputs, module=module, **{**options, "model": module.model})

    def provider(self, provider_key: str, module: Base) -> LLMProvider:
        """An instance of ``provider_key``, configured with ``module`` (whose model may be unset)."""
        scoped = module.model_copy(update={"model": split_model_name(module.model)[1] if module.model else None})
        return get_provider_class(provider_key)(None, LLMProvider.prepare_module(scoped))


_gateway = LLMGateway()


def get_llm() -> LLMGateway:
    return _gateway
