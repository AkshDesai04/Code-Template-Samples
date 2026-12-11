"""
Liveness and readiness.

``/health`` is unauthenticated and says nothing beyond "the process answers",
for load-balancer probes. ``/ready`` checks configuration only; it never calls
a provider, so probing it costs nothing and cannot leak provider state.
"""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from api.config import Settings, settings_dependency
from api.dependencies import authorize
from api.errors import ApiError
from api.services.policy import resolve_model_chain

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _default_model_usable(settings: Settings) -> bool:
    if not settings.default_model:
        return True
    try:
        resolve_model_chain(settings.default_model, None, settings)
    except ApiError:
        return False
    return True


@router.get("/ready", dependencies=[Depends(authorize)])
def ready(request: Request, settings: Settings = Depends(settings_dependency)) -> JSONResponse:
    checks = {
        "authentication": request.app.state.authenticator.configured,
        "model_allow_list": bool(settings.allowed_models) or settings.is_development,
        "default_model": _default_model_usable(settings),
    }
    is_ready = all(checks.values())
    body = {"status": "ready" if is_ready else "not_ready", "checks": checks}
    return JSONResponse(body, status_code=200 if is_ready else 503)
