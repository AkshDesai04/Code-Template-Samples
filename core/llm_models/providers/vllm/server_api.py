"""
vLLM endpoints beyond Chat Completions: tokenizer, scoring, reranking, discovery.

They are reached through the OpenAI SDK client's generic ``post`` so the key,
timeouts and connection pool are shared. Absolute URLs are used because the
tokenizer, score and rerank routes live at the server root, not under ``/v1``.
"""

from typing import Any, Dict, List, Optional, Union

from core.llm_models.providers.openai_compat.request_builder import encode_tool
from core.llm_models.providers.openai_compat.messages import build_messages
from core.llm_models.providers.vllm.config import PROVIDER_NAME
from core.llm_models.providers.vllm.request_builder import VLLM_DIALECT
from core.llm_models.schemas import GenerationRequest, ModelInfo, Transcription

CONTEXT_WINDOW_FIELD: str = "max_model_len"


def post_json(client: Any, url: str, body: Dict[str, Any]) -> Dict[str, Any]:
    # The SDK needs the parameterised form: a bare ``dict`` fails to parse.
    return client.post(url, cast_to=Dict[str, Any], body=body)


def count_tokens(client: Any, root: str, request: GenerationRequest) -> int:
    body: Dict[str, Any] = {"model": request.model, "messages": build_messages(request, VLLM_DIALECT)}
    if request.tools:
        body["tools"] = [encode_tool(tool) for tool in request.tools]
    return int(post_json(client, f"{root}/tokenize", body)["count"])


def rerank(client: Any, root: str, model: str, query: str, documents: List[str], top_n: Optional[int]) -> List[dict]:
    """Returns ``{index, score, text}`` entries ordered best first."""
    body: Dict[str, Any] = {"model": model, "query": query, "documents": documents}
    if top_n is not None:
        body["top_n"] = top_n
    results = post_json(client, f"{root}/rerank", body)["results"]
    return [
        {"index": item["index"], "score": item["relevance_score"], "text": (item.get("document") or {}).get("text")}
        for item in results
    ]


def score(client: Any, root: str, model: str, text_1: str, text_2: Union[str, List[str]]) -> List[float]:
    """One similarity score per entry of ``text_2``, in input order."""
    body = {"model": model, "text_1": text_1, "text_2": text_2}
    data = sorted(post_json(client, f"{root}/score", body)["data"], key=lambda item: item["index"])
    return [item["score"] for item in data]


def to_model_info(model: Any) -> ModelInfo:
    return ModelInfo(
        id=model.id,
        provider=PROVIDER_NAME,
        context_window=getattr(model, CONTEXT_WINDOW_FIELD, None),
        details={"owned_by": getattr(model, "owned_by", None), "root": getattr(model, "root", None)},
    )


def to_transcription(result: Any) -> Transcription:
    """``response_format="text"`` yields a bare string; JSON formats an object."""
    if isinstance(result, str):
        return Transcription(text=result)
    segments = [s if isinstance(s, dict) else s.model_dump() for s in getattr(result, "segments", None) or []]
    return Transcription(
        text=result.text,
        language=getattr(result, "language", None),
        duration_seconds=getattr(result, "duration", None),
        segments=segments,
    )
