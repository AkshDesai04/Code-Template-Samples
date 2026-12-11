"""
``GET /v1/providers`` and ``GET /v1/models``.

Capabilities are read from the provider class, which needs no credentials or
network. A provider whose module fails to import (missing SDK, broken adapter)
is reported as unavailable instead of failing the whole listing.
"""

from typing import Any

from fastapi import APIRouter, Depends, Query

from api.config import Settings, settings_dependency
from api.dependencies import authorize
from api.services.llm import LLMGateway, get_llm
from api.services.module_factory import ApiChatModule
from api.services.policy import check_provider_allowed
from api.services.serialization import to_jsonable
from core.llm_models.registry import get_provider_class, registered_providers
from utils.logging import get_logger

logger = get_logger("API.Models")

MAX_PROVIDER_PARAM_CHARS: int = 32

router = APIRouter(prefix="/v1", tags=["models"], dependencies=[Depends(authorize)])


def _describe(provider_key: str) -> dict[str, Any]:
    try:
        provider_class = get_provider_class(provider_key)
    except Exception as error:
        logger.warning(f"Provider '{provider_key}' is unavailable ({type(error).__name__}).")
        return {"name": provider_key, "available": False, "capabilities": []}
    capabilities = sorted(capability.value for capability in provider_class.capabilities)
    return {"name": provider_key, "available": True, "capabilities": capabilities}


@router.get("/providers")
def list_providers() -> dict[str, Any]:
    return {"providers": [_describe(key) for key in registered_providers()]}


@router.get("/models")
def list_models(provider: str = Query(min_length=1, max_length=MAX_PROVIDER_PARAM_CHARS),
                settings: Settings = Depends(settings_dependency),
                llm: LLMGateway = Depends(get_llm)) -> dict[str, Any]:
    provider_key = check_provider_allowed(provider, settings)
    instance = llm.provider(provider_key, ApiChatModule(models=[], timeout=settings.llm_timeout_seconds))
    return {"provider": provider_key, "models": [to_jsonable(model) for model in instance.list_models()]}
