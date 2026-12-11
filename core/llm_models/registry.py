"""
The provider registry.

Maps a canonical provider key to the class that implements it. Classes are
imported lazily, so using one provider never requires another's SDK to be
installed or its credentials to be present.
"""

from importlib import import_module
from typing import Type

from core.llm_models.base_provider import LLMProvider

# Canonical provider key -> "module.path:ClassName"
_PROVIDER_PATHS: dict[str, str] = {
    "google": "core.llm_models.providers.gemini:GeminiProvider",
    "openai": "core.llm_models.providers.openai:OpenAIProvider",
    "anthropic": "core.llm_models.providers.anthropic:AnthropicProvider",
    "ollama": "core.llm_models.providers.ollama:OllamaProvider",
    "vllm": "core.llm_models.providers.vllm:VLLMProvider",
    "perplexity": "core.llm_models.providers.perplexity:PerplexityProvider",
}


def register_provider(key: str, path: str) -> None:
    """Registers (or replaces) a provider. ``path`` is "module.path:ClassName"."""
    if ":" not in path:
        raise ValueError(f"Provider path must look like 'module.path:ClassName', got '{path}'.")
    _PROVIDER_PATHS[key] = path


def registered_providers() -> tuple[str, ...]:
    return tuple(_PROVIDER_PATHS)


def get_provider_class(key: str) -> Type[LLMProvider]:
    """Imports and returns the provider class registered under ``key``."""
    path = _PROVIDER_PATHS.get(key)
    if path is None:
        known = ", ".join(sorted(_PROVIDER_PATHS))
        raise ValueError(f"Unsupported provider: '{key}'. Known providers: {known}.")

    module_path, _, class_name = path.partition(":")
    return getattr(import_module(module_path), class_name)
