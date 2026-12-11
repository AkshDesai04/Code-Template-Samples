"""
Model management on top of the Ollama client: on-demand pulling, listing,
running-model inspection and batch embeddings.
"""

import time
from itertools import chain
from typing import Any, Callable, Iterator, List, Optional, TypeVar

from utils.logging import get_logger
from core.llm_models.providers.ollama.config import PROVIDER_NAME, is_auto_pull_enabled
from core.llm_models.providers.ollama.error_map import is_model_missing
from core.llm_models.schemas.results import ModelInfo, Usage
from core.llm_models.usage import record_usage

logger = get_logger("OllamaModels")

EMBEDDING_MODULE_NAME: str = "Embedding"
T = TypeVar("T")


def with_auto_pull(client: Any, model: str, operation: Callable[[], T]) -> T:
    """Runs ``operation``; on a missing model, pulls it once, but only when the operator opted in."""
    try:
        return operation()
    except Exception as error:
        if not (is_model_missing(error) and is_auto_pull_enabled()):
            raise
        logger.info(f"Model '{model}' is not installed; pulling it (OLLAMA_AUTO_PULL is enabled).")
        client.pull(model)
        return operation()


def open_chat_stream(client: Any, arguments: dict[str, Any]) -> Iterator[Any]:
    """
    Opens a chat stream and reads its first chunk. The SDK only raises HTTP
    errors (such as a missing model) while iterating, and the pull-and-retry
    must happen before any output reaches the caller.
    """
    def open_stream() -> Iterator[Any]:
        chunks = iter(client.chat(**arguments))
        first = next(chunks, None)
        return chain([] if first is None else [first], chunks)

    return with_auto_pull(client, arguments["model"], open_stream)


def pull_model(client: Any, name: str) -> str:
    return client.pull(name).status or ""


def list_models(client: Any) -> List[ModelInfo]:
    """Context length is left unset: it needs one ``show`` call per model."""
    models: List[ModelInfo] = []
    for entry in client.list().models:
        details = entry.details.model_dump(exclude_none=True) if entry.details else {}
        details.update({"size_bytes": int(entry.size) if entry.size is not None else None, "digest": entry.digest})
        models.append(ModelInfo(id=entry.model or "", provider=PROVIDER_NAME, display_name=entry.model, details=details))
    return models


def running_models(client: Any) -> List[ModelInfo]:
    """Models currently loaded in memory, with the context length they were loaded with."""
    return [
        ModelInfo(
            id=entry.model or "", provider=PROVIDER_NAME, display_name=entry.model,
            context_window=entry.context_length,
            details={"size_vram_bytes": int(entry.size_vram) if entry.size_vram is not None else None},
        )
        for entry in client.ps().models
    ]


def embed(client: Any, model: str, texts: List[str], *, module_name: str = EMBEDDING_MODULE_NAME,
          dimensions: Optional[int] = None, **kwargs: Any) -> List[List[float]]:
    started = time.monotonic()
    arguments = {"model": model, "input": texts, "dimensions": dimensions, **kwargs}
    arguments = {key: value for key, value in arguments.items() if value is not None}
    response = with_auto_pull(client, model, lambda: client.embed(**arguments))
    usage = Usage(input_tokens=response.prompt_eval_count or 0)
    record_usage(module_name, model, usage, time.monotonic() - started)
    return [list(vector) for vector in response.embeddings]
