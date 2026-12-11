"""
Model providers.

Provider classes are resolved lazily so that importing this package never
requires every provider's SDK to be installed. Prefer ``ModelRouter`` (or
``core.llm_models.registry.get_provider_class``) over importing these directly.
"""

from importlib import import_module
from typing import Any

_PROVIDER_MODULES: dict[str, str] = {
    "GeminiProvider": "core.llm_models.providers.gemini",
    "OpenAIProvider": "core.llm_models.providers.openai",
    "AnthropicProvider": "core.llm_models.providers.anthropic",
    "OllamaProvider": "core.llm_models.providers.ollama",
    "VLLMProvider": "core.llm_models.providers.vllm",
    "PerplexityProvider": "core.llm_models.providers.perplexity",
}

__all__ = list(_PROVIDER_MODULES)


def __getattr__(name: str) -> Any:
    module_path = _PROVIDER_MODULES.get(name)
    if module_path is None:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    return getattr(import_module(module_path), name)
