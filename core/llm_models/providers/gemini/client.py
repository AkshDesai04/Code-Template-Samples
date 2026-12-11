"""
Builds the google-genai client for either authentication mode.

GEMINI_KEY_TYPE selects between a Developer API key and a Vertex AI service
account. The client is shared process-wide through the client cache, keyed by a
fingerprint of the configuration rather than the configuration itself.
"""

from typing import Any, Optional

from google import genai
from google.genai import types

from utils.env import (
    GEMINI_API_KEY_NAME,
    GEMINI_KEY_TYPE_SERVICE_ACC_JSON,
    get_gemini_key_type,
    get_secret,
    load_gemini_service_account_credentials,
    resolve_gemini_location,
    resolve_gemini_project,
)
from utils.logging import get_logger
from core.llm_models.client_cache import fingerprint, get_client
from core.llm_models.timeouts import client_timeout_seconds

logger = get_logger("GeminiClient")

PROVIDER_NAME: str = "google"
# One attempt per SDK call: core.llm_models.retry is the only retry layer.
SINGLE_ATTEMPT: int = 1
MILLISECONDS_PER_SECOND: int = 1000


def _http_options() -> types.HttpOptions:
    """
    The timeout is set on the client so embeddings, Imagen, files, listings and
    token counts are bounded too; a module's own timeout still overrides it per
    generate call. The SDK takes milliseconds.
    """
    return types.HttpOptions(
        timeout=int(client_timeout_seconds() * MILLISECONDS_PER_SECOND),
        retry_options=types.HttpRetryOptions(attempts=SINGLE_ATTEMPT),
    )


def _api_key_client(api_key: str) -> Any:
    logger.info("Initializing Gemini client with API key auth.")
    return genai.Client(api_key=api_key, http_options=_http_options())


def _vertex_client() -> Any:
    credentials = load_gemini_service_account_credentials()
    project = resolve_gemini_project(credentials)
    location = resolve_gemini_location()
    logger.info(f"Initializing Gemini client with Vertex AI auth (project={project}, location={location}).")
    return genai.Client(
        vertexai=True, project=project, location=location,
        credentials=credentials, http_options=_http_options(),
    )


def uses_vertex() -> bool:
    return get_gemini_key_type() == GEMINI_KEY_TYPE_SERVICE_ACC_JSON


def resolve_api_key(api_key: Optional[str], vertex: bool) -> Optional[str]:
    """The Developer API key; Vertex AI authenticates with credentials instead."""
    return None if vertex else api_key or get_secret(GEMINI_API_KEY_NAME)


def gemini_client(api_key: Optional[str], vertex: bool) -> Any:
    """
    Returns the shared client. Vertex clients are keyed by location only:
    loading the service account to learn more would cost a file read and a
    credential build on every call, which the cache exists to avoid.
    """
    if vertex:
        return get_client(PROVIDER_NAME, fingerprint("vertex", resolve_gemini_location()), _vertex_client)
    return get_client(PROVIDER_NAME, fingerprint("api_key", api_key), lambda: _api_key_client(api_key))
