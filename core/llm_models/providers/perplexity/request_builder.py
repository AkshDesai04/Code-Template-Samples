"""
GenerationRequest -> Perplexity Chat Completions arguments.

Search controls beyond the neutral request (``search_mode``, ``return_images``,
``return_related_questions``, ``web_search_options``, ``search_after_date_filter``,
...) are passed as ``provider_options`` and travel in ``extra_body``.
"""

from dataclasses import replace

from core.llm_models.providers.openai_compat import ChatDialect, build_chat_kwargs
from core.llm_models.schemas import GenerationRequest

PROVIDER_NAME: str = "perplexity"
DEEP_RESEARCH_MARKER: str = "deep-research"
JSON_OBJECT_FORMAT: str = "json_object"

PERPLEXITY_DIALECT = ChatDialect(
    provider=PROVIDER_NAME,
    supports_reasoning_effort=True,
    split_think_tags=True,  # the sonar-reasoning models think inline
    extra_body_fields={
        "search_domain_filter": "search_domain_filter",
        "search_recency_filter": "search_recency_filter",
        "return_citations": "return_citations",
    },
)


def build_kwargs(request: GenerationRequest) -> dict:
    # Only the deep-research model has an effort setting; others reject it.
    if DEEP_RESEARCH_MARKER not in request.model:
        request = replace(request, reasoning=None)
    kwargs = build_chat_kwargs(request, PERPLEXITY_DIALECT)
    # json_object is unsupported; JSON-only requests rely on the prompt and the
    # base class's parsing, while schemas still use json_schema.
    if kwargs.get("response_format", {}).get("type") == JSON_OBJECT_FORMAT:
        del kwargs["response_format"]
    return kwargs
