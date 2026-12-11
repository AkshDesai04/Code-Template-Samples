"""
Explicit context caching and token counting.

A cache stores a long prefix (documents, a big system prompt, tool
declarations) server-side; later calls name it in ``cached_content`` and pay
the cached-token rate for that prefix. Implicit caching needs none of this and
applies automatically on current models.
"""

from typing import Any, Optional

from google.genai import types

from core.llm_models.providers.gemini.contents import build_contents
from core.llm_models.providers.gemini.request_builder import tools
from core.llm_models.schemas import GenerationRequest

DEFAULT_CACHE_TTL: str = "3600s"
USER_ROLE: str = "user"


def create_cache(client: Any, request: GenerationRequest, ttl: str = DEFAULT_CACHE_TTL,
                 display_name: Optional[str] = None) -> str:
    """Caches the request's messages, system prompt and tools; returns the cache name."""
    cache = client.caches.create(model=request.model, config=types.CreateCachedContentConfig(
        contents=build_contents(request.messages, client),
        system_instruction=request.system,
        tools=tools(request) or None,
        ttl=ttl,
        display_name=display_name,
    ))
    return cache.name


def count_tokens(client: Any, request: GenerationRequest, vertex: bool) -> int:
    """
    The Developer API's count_tokens accepts neither a system instruction nor
    tools, so there the system prompt is counted as a leading user turn (close,
    not exact) and tool declarations are not counted.
    """
    contents = build_contents(request.messages, client)
    if vertex:
        config = types.CountTokensConfig(system_instruction=request.system, tools=tools(request) or None)
        return client.models.count_tokens(model=request.model, contents=contents, config=config).total_tokens or 0

    if request.system:
        contents.insert(0, types.Content(role=USER_ROLE, parts=[types.Part(text=request.system)]))
    return client.models.count_tokens(model=request.model, contents=contents).total_tokens or 0
