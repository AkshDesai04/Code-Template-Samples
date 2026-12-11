"""
Gemini text embeddings.

Inputs are sent in batches of the API's per-request limit. The Developer API
reports no token usage for embeddings, so the cost is recorded from a
count_tokens call there; Vertex AI reports per-embedding token counts.
"""

import time
from typing import Any, Callable, Optional, Union

from google.genai import types

from utils.logging import get_logger
from core.llm_models.model_names import strip_provider_prefix
from core.llm_models.schemas import Usage
from core.llm_models.usage import record_usage

logger = get_logger("GeminiEmbeddings")

DEFAULT_EMBED_TASK_TYPE: str = "RETRIEVAL_DOCUMENT"
DEFAULT_EMBED_DIMENSIONS: int = 1536
EMBED_BATCH_SIZE: int = 100
EMBEDDING_MODULE_NAME: str = "Embedding"

Embedding = list[float]


def _reported_tokens(response: types.EmbedContentResponse) -> Optional[int]:
    counts = [
        embedding.statistics.token_count
        for embedding in response.embeddings or []
        if embedding.statistics is not None and embedding.statistics.token_count is not None
    ]
    return int(sum(counts)) if counts else None


def _counted_tokens(client: Any, model: str, texts: list[str]) -> int:
    """Cost tracking must never fail an embedding call that already succeeded."""
    try:
        return client.models.count_tokens(model=model, contents=texts).total_tokens or 0
    except Exception as error:
        logger.warning(f"Could not count embedding tokens for {model}: {type(error).__name__}.")
        return 0


def embed(
    client: Any,
    call: Callable[[Callable[[], Any]], Any],
    text: Union[str, list[str]],
    model: str,
    task_type: Optional[str] = DEFAULT_EMBED_TASK_TYPE,
    dimensions: Optional[int] = DEFAULT_EMBED_DIMENSIONS,
    **options: Any,
) -> Union[Embedding, list[Embedding]]:
    """
    ``call`` runs one SDK request with the provider's retry and error
    translation. ``options`` are extra EmbedContentConfig fields (title, ...).
    """
    target = strip_provider_prefix(model)
    texts = [text] if isinstance(text, str) else list(text)
    config = types.EmbedContentConfig(
        task_type=task_type, output_dimensionality=dimensions if dimensions and dimensions > 0 else None, **options,
    )
    started = time.monotonic()
    vectors: list[Embedding] = []
    tokens = 0

    for offset in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[offset:offset + EMBED_BATCH_SIZE]
        response = call(lambda: client.models.embed_content(model=target, contents=batch, config=config))
        vectors.extend(list(embedding.values or []) for embedding in response.embeddings or [])
        reported = _reported_tokens(response)
        tokens += reported if reported is not None else _counted_tokens(client, target, batch)

    record_usage(EMBEDDING_MODULE_NAME, target, Usage(input_tokens=tokens), time.monotonic() - started)
    return vectors[0] if isinstance(text, str) else vectors
