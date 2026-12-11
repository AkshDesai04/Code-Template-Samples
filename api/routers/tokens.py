"""``POST /v1/tokens/count``: the chat body in, the input-token count out, no generation."""

from fastapi import APIRouter, Depends

from api.config import Settings, settings_dependency
from api.dependencies import authorize
from api.schemas.chat import ChatRequest
from api.services.llm import LLMGateway, get_llm
from api.services.module_factory import build_chat_module

router = APIRouter(prefix="/v1", tags=["tokens"], dependencies=[Depends(authorize)])


@router.post("/tokens/count")
def count_tokens(body: ChatRequest, settings: Settings = Depends(settings_dependency),
                 llm: LLMGateway = Depends(get_llm)) -> dict[str, int | str]:
    module = build_chat_module(body.model_copy(update={"stream": False}), settings)
    return {"model": module.model, "input_tokens": llm.count_tokens(module)}
