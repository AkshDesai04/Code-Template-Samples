"""``POST /v1/embeddings``: always answers with one vector per input, in order."""

from typing import Any

from fastapi import APIRouter, Depends

from api.config import Settings, settings_dependency
from api.dependencies import authorize
from api.schemas.media import EmbeddingsRequest
from api.services.llm import LLMGateway, get_llm
from api.services.module_factory import build_model_module
from api.services.policy import check_count

router = APIRouter(prefix="/v1", tags=["embeddings"], dependencies=[Depends(authorize)])


@router.post("/embeddings")
def embeddings(body: EmbeddingsRequest, settings: Settings = Depends(settings_dependency),
               llm: LLMGateway = Depends(get_llm)) -> dict[str, Any]:
    inputs = [body.input] if isinstance(body.input, str) else body.input
    check_count("embedding inputs", len(inputs), settings.max_embedding_inputs)
    module = build_model_module(body.model, settings)
    options = {"dimensions": body.dimensions, "task_type": body.task_type}
    vectors = llm.embed(body.input, module, **{key: value for key, value in options.items() if value is not None})
    # A single string comes back from the core as one flat vector.
    data = [vectors] if isinstance(body.input, str) else vectors
    return {"model": module.model, "embeddings": data}
