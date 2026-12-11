"""
Shared helpers for the offline Gemini provider tests: a provider wired to a
mocked SDK client, and builders for real google.genai response objects.
"""

from typing import Any, Optional
from unittest.mock import MagicMock, patch

from google.genai import types

from core.llm_models.providers.gemini.provider import GeminiProvider
from core.modules.base import Base

PROVIDER_MODULE: str = "core.llm_models.providers.gemini.provider"
TEST_MODEL: str = "gemini-2.5-flash"


def make_provider(vertex: bool = False, model: str = TEST_MODEL) -> tuple[GeminiProvider, MagicMock]:
    client = MagicMock(name="genai.Client")
    with patch(f"{PROVIDER_MODULE}.uses_vertex", return_value=vertex), \
            patch(f"{PROVIDER_MODULE}.gemini_client", return_value=client):
        provider = GeminiProvider(api_key="dummy", base=Base(model=model))
    return provider, client


def usage(prompt: int = 10, candidates: int = 5, cached: int = 0, thoughts: int = 0,
          tool_use: int = 0) -> types.GenerateContentResponseUsageMetadata:
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt, candidates_token_count=candidates, cached_content_token_count=cached,
        thoughts_token_count=thoughts, tool_use_prompt_token_count=tool_use,
    )


def response(*parts: types.Part, finish: Optional[str] = "STOP", usage_metadata: Any = None,
             **candidate_fields: Any) -> types.GenerateContentResponse:
    candidate = types.Candidate(
        content=types.Content(role="model", parts=list(parts)) if parts else None,
        finish_reason=finish, **candidate_fields,
    )
    return types.GenerateContentResponse(
        candidates=[candidate], usage_metadata=usage_metadata, response_id="resp-1",
    )


def text_response(text: str = "Hello!") -> types.GenerateContentResponse:
    return response(types.Part(text=text), usage_metadata=usage())
