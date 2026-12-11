"""
Connection settings for the Ollama provider.

Kept apart from the provider class so the error mapper and the model helpers
can share them without importing the provider.
"""

from types import ModuleType
from typing import Optional
from urllib.parse import urlsplit

from utils.env import get_secret

PROVIDER_NAME: str = "ollama"
DEFAULT_HOST: str = "http://localhost:11434"
HOST_SECRET: str = "OLLAMA_URL"
KEY_SECRET: str = "OLLAMA_KEY"
AUTO_PULL_SECRET: str = "OLLAMA_AUTO_PULL"
TRUTHY_VALUES: frozenset = frozenset({"1", "true", "yes"})
MISSING_SDK_MESSAGE: str = "The 'ollama' package is required for the Ollama provider. Install it with: pip install ollama"


def load_sdk() -> ModuleType:
    """Imports the SDK lazily so the rest of the app works without it installed."""
    try:
        import ollama
    except ImportError as error:
        raise ImportError(MISSING_SDK_MESSAGE) from error
    return ollama


def resolve_host() -> str:
    return get_secret(HOST_SECRET, raise_error=False) or DEFAULT_HOST


def resolve_api_key(explicit: Optional[str]) -> Optional[str]:
    return explicit or get_secret(KEY_SECRET, raise_error=False) or None


def is_auto_pull_enabled() -> bool:
    """Pulling is opt-in: behind an HTTP API it would let any caller fill the disk."""
    return str(get_secret(AUTO_PULL_SECRET, raise_error=False) or "").strip().lower() in TRUTHY_VALUES


def display_host(host: str) -> str:
    """Host and port only, so credentials embedded in the URL never reach a message."""
    parsed = urlsplit(host if "//" in host else f"//{host}")
    if not parsed.hostname:
        return "the configured host"
    return f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname
