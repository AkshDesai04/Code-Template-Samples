"""
Credentials and the shared SDK client for the OpenAI provider.

openai_compat.build_client only knows a key and a base URL; OpenAI accounts
also scope requests by organization and project, so the client is built here.
"""

from typing import Any, Optional

from utils.env import get_secret
from core.llm_models.client_cache import fingerprint, get_client
from core.llm_models.timeouts import client_timeout_seconds

PROVIDER_NAME: str = "openai"
API_KEY_SECRET: str = "OPEN_AI_KEY"
BASE_URL_SECRET: str = "OPENAI_BASE_URL"
ORGANIZATION_SECRET: str = "OPENAI_ORG_ID"
PROJECT_SECRET: str = "OPENAI_PROJECT_ID"


def resolve_api_key(api_key: Optional[str]) -> str:
    return api_key or get_secret(API_KEY_SECRET)


def build_client(api_key: str) -> Any:
    """
    Returns the process-wide client for this account configuration. SDK
    retries are off because core.llm_models.retry is the only retry layer; the
    timeout is the shared backstop, which a module's own timeout overrides.
    """
    base_url = get_secret(BASE_URL_SECRET, raise_error=False) or None
    organization = get_secret(ORGANIZATION_SECRET, raise_error=False) or None
    project = get_secret(PROJECT_SECRET, raise_error=False) or None

    def create() -> Any:
        from openai import OpenAI

        return OpenAI(api_key=api_key, organization=organization, project=project, base_url=base_url, max_retries=0,
                      timeout=client_timeout_seconds())

    return get_client(PROVIDER_NAME, fingerprint(api_key, base_url, organization, project), create)
