"""
Non-chat modalities: image generation, speech synthesis and transcription.

Each one runs on the provider named by the (allow-listed) model, and that
exact model is passed to the provider method explicitly: nothing else (a
provider default, the module's model) may decide which model is billed.
Providers that lack the capability raise UnsupportedFeatureError, which the
error handlers turn into a 501 with a clear message.
"""

from typing import Any

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import Response

from api.config import Settings, settings_dependency
from api.dependencies import authorize
from api.errors import ApiError
from api.schemas.chat import MAX_MODEL_NAME_CHARS
from api.schemas.media import ImageGenerationRequest, OPTION_TOKEN_PATTERN, SpeechRequest
from api.services.llm import LLMGateway, get_llm
from api.services.module_factory import ApiChatModule, build_model_module
from api.services.policy import check_count
from api.services.serialization import to_jsonable
from api.services.uploads import read_upload
from core.llm_models.base_provider import LLMProvider
from core.llm_models.model_names import split_model_name
from core.llm_models.schemas import MediaPart

DEFAULT_AUDIO_MIME: str = "audio/mpeg"
TRANSCRIBABLE_PREFIXES: tuple[str, ...] = ("audio/", "video/")

router = APIRouter(prefix="/v1", tags=["media"], dependencies=[Depends(authorize)])


def _provider_for(model: str, settings: Settings, llm: LLMGateway) -> tuple[LLMProvider, ApiChatModule, str]:
    """The provider, the module, and the bare id of the model that passed the allow-list."""
    module = build_model_module(model, settings)
    provider_key, bare_model = split_model_name(module.model)
    return llm.provider(provider_key, module), module, bare_model


def _without_none(**options: Any) -> dict[str, Any]:
    return {key: value for key, value in options.items() if value is not None}


@router.post("/images/generations")
def generate_images(body: ImageGenerationRequest, settings: Settings = Depends(settings_dependency),
                    llm: LLMGateway = Depends(get_llm)) -> dict[str, Any]:
    check_count("images", body.n, settings.max_image_count)
    provider, module, bare_model = _provider_for(body.model, settings, llm)
    images = provider.generate_image(body.prompt, model=bare_model, **_without_none(n=body.n, size=body.size))
    return {"model": module.model, "images": [to_jsonable(image) for image in images]}


@router.post("/audio/speech")
def synthesize_speech(body: SpeechRequest, settings: Settings = Depends(settings_dependency),
                      llm: LLMGateway = Depends(get_llm)) -> Response:
    provider, _, bare_model = _provider_for(body.model, settings, llm)
    options = _without_none(voice=body.voice, format=body.format, speed=body.speed)
    audio = provider.synthesize_speech(body.input, model=bare_model, **options)
    return Response(content=audio.to_bytes(), media_type=audio.mime_type or DEFAULT_AUDIO_MIME)


@router.post("/audio/transcriptions")
def transcribe(file: UploadFile = File(),
               model: str = Form(min_length=1, max_length=MAX_MODEL_NAME_CHARS),
               language: str | None = Form(default=None, pattern=OPTION_TOKEN_PATTERN),
               settings: Settings = Depends(settings_dependency),
               llm: LLMGateway = Depends(get_llm)) -> dict[str, Any]:
    provider, module, bare_model = _provider_for(model, settings, llm)
    data, mime_type, name = read_upload(file, settings)
    if not mime_type.startswith(TRANSCRIBABLE_PREFIXES):
        raise ApiError(415, "unsupported_media_type", "Transcription needs an audio or video file.")
    audio = MediaPart.from_bytes(data, mime_type, name=name)
    transcript = provider.transcribe(audio, model=bare_model, **_without_none(language=language))
    return {"model": module.model, **to_jsonable(transcript)}
