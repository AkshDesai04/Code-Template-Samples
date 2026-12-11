"""
vLLM connection settings, resolved from the environment.
"""

from typing import Optional

from utils.env import get_secret

PROVIDER_NAME: str = "vllm"
DEFAULT_BASE_URL: str = "http://localhost:8000/v1"
# The OpenAI SDK insists on a key even though most vLLM servers are unauthenticated.
PLACEHOLDER_API_KEY: str = "EMPTY"
OPENAI_ROUTE_PREFIX: str = "/v1"


def resolve_base_url() -> str:
    return get_secret("VLLM_URL", raise_error=False) or DEFAULT_BASE_URL


def resolve_api_key(api_key: Optional[str]) -> str:
    return api_key or get_secret("VLLM_KEY", raise_error=False) or PLACEHOLDER_API_KEY


def server_root(base_url: str) -> str:
    """
    The URL without its ``/v1`` suffix. vLLM serves /tokenize, /score and
    /rerank at the server root, outside the OpenAI-compatible prefix.
    """
    return base_url.rstrip("/").removesuffix(OPENAI_ROUTE_PREFIX)
