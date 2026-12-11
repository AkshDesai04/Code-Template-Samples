"""
Google Gemini provider (Developer API key or Vertex AI service account).

The class only wires the pieces together: request_builder translates the
neutral request, response_handler / stream_handler translate the result back,
error_translation classifies failures. Everything provider-independent lives in
LLMProvider.
"""

from typing import Any, Callable, ClassVar, Iterator, List, Optional, TypeVar, Union

from core.llm_models.base_provider import LLMProvider
from core.llm_models.capabilities import Capability
from core.llm_models.errors import LLMError
from core.llm_models.providers.gemini import caching, embeddings, media_generation, media_handler
from core.llm_models.providers.gemini.client import gemini_client, resolve_api_key, uses_vertex
from core.llm_models.providers.gemini.error_translation import translate_error
from core.llm_models.providers.gemini.request_builder import build_request
from core.llm_models.providers.gemini.response_handler import parse_response
from core.llm_models.providers.gemini.stream_handler import stream_events
from core.llm_models.retry import DEFAULT_MAX_ATTEMPTS, call_with_retry
from core.llm_models.schemas import (
    FileReference, GenerationRequest, LLMResponse, MediaPart, ModelInfo, StreamEvent, Transcription,
)
from core.modules.base import Base as BaseModule

MODEL_RESOURCE_PREFIX: str = "models/"
SINGLE_ATTEMPT: int = 1
T = TypeVar("T")


class GeminiProvider(LLMProvider):
    name: ClassVar[str] = "google"
    # FILES is available with an API key only; on Vertex AI the calls raise
    # UnsupportedFeatureError.
    capabilities: ClassVar[frozenset] = frozenset({
        Capability.CHAT, Capability.STREAMING, Capability.STRUCTURED_OUTPUT, Capability.TOOLS,
        Capability.NATIVE_TOOLS, Capability.REASONING, Capability.PROMPT_CACHING, Capability.LOGPROBS,
        Capability.CITATIONS, Capability.VISION, Capability.DOCUMENT_INPUT, Capability.AUDIO_INPUT,
        Capability.VIDEO_INPUT, Capability.EMBEDDINGS, Capability.TOKEN_COUNTING, Capability.MODEL_LISTING,
        Capability.FILES, Capability.IMAGE_GENERATION, Capability.SPEECH, Capability.TRANSCRIPTION,
    })

    def __init__(self, api_key: Optional[str], base: BaseModule):
        self.uses_vertex = uses_vertex()
        super().__init__(resolve_api_key(api_key, self.uses_vertex), base)
        self.client = gemini_client(self.api_key, self.uses_vertex)

    # -- Contract ---------------------------------------------------------

    def _generate(self, request: GenerationRequest) -> LLMResponse:
        response = self.client.models.generate_content(**build_request(request, self.client, self.uses_vertex))
        return parse_response(response)

    def _stream(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        chunks = self.client.models.generate_content_stream(**build_request(request, self.client, self.uses_vertex))
        return stream_events(chunks, request.model)

    def translate_error(self, error: Exception) -> LLMError:
        return translate_error(error)

    def call_sdk(self, operation: Callable[[], T], max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> T:
        """Runs a one-off SDK call (files, embeddings, Imagen) under the shared retry policy."""
        return call_with_retry(
            operation, translate=self.translate_error, max_attempts=max_attempts, description=f"{self.name} SDK call",
        )

    # -- Media & files ----------------------------------------------------

    # An upload is not idempotent and its processing poll can take minutes, so
    # the whole operation runs once (errors still translated); only the status
    # reads inside the poll are retried, through ``self.call_sdk``.

    def upload_media(self, file_bytes: bytes, mime_type: str) -> MediaPart:
        return self.call_sdk(
            lambda: media_handler.upload_media(self.client, self.uses_vertex, file_bytes, mime_type, self.call_sdk),
            SINGLE_ATTEMPT,
        )

    def upload_file(self, file_bytes: bytes, mime_type: str, name: Optional[str] = None) -> FileReference:
        self._require_files_api()
        stored = self.call_sdk(
            lambda: media_handler.upload(self.client, file_bytes, mime_type, display_name=name, retry=self.call_sdk),
            SINGLE_ATTEMPT,
        )
        return media_handler.file_reference(stored)

    def delete_file(self, file_id: str) -> None:
        self._require_files_api()
        self.call_sdk(lambda: self.client.files.delete(name=media_handler.file_name(file_id)))

    def _require_files_api(self) -> None:
        if self.uses_vertex:
            raise self.unsupported(Capability.FILES)

    # -- Other capabilities ------------------------------------------------

    def embed_content(
        self,
        text: Union[str, List[str]],
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        task_type: Optional[str] = None,
        **kwargs: Any,
    ) -> Union[List[float], List[List[float]]]:
        """Unset ``task_type`` / ``dimensions`` take the embeddings module defaults."""
        return embeddings.embed(
            self.client, self.call_sdk, text, model or self.model_name,
            task_type=task_type or embeddings.DEFAULT_EMBED_TASK_TYPE,
            dimensions=embeddings.DEFAULT_EMBED_DIMENSIONS if dimensions is None else dimensions, **kwargs,
        )

    def _count_tokens(self, request: GenerationRequest) -> int:
        return self.call_sdk(lambda: caching.count_tokens(self.client, request, self.uses_vertex), request.max_attempts)

    def list_models(self) -> List[ModelInfo]:
        return [
            ModelInfo(
                id=(model.name or "").removeprefix(MODEL_RESOURCE_PREFIX),
                provider=self.name,
                display_name=model.display_name,
                context_window=model.input_token_limit,
                max_output_tokens=model.output_token_limit,
                details={"description": model.description, "supported_actions": model.supported_actions},
            )
            for model in self.call_sdk(lambda: list(self.client.models.list()))
        ]

    def generate_image(self, prompt: str, *, model: Optional[str] = None, n: Optional[int] = None,
                       size: Optional[str] = None, **options: Any) -> List[MediaPart]:
        return media_generation.generate_image(self, prompt, model=model, n=n, size=size, **options)

    def synthesize_speech(self, text: str, *, model: Optional[str] = None, voice: Optional[str] = None,
                          format: Optional[str] = None, speed: Optional[float] = None, **options: Any) -> MediaPart:
        return media_generation.synthesize_speech(
            self, text, model=model, voice=voice, format=format, speed=speed, **options,
        )

    def transcribe(self, audio: MediaPart, *, model: Optional[str] = None, language: Optional[str] = None,
                   **options: Any) -> Transcription:
        return media_generation.transcribe(self, audio, model=model, language=language, **options)

    # -- Explicit context caching ----------------------------------------

    def create_cache(self, module: Any, uploaded_file: Any = None, ttl: str = caching.DEFAULT_CACHE_TTL,
                     display_name: Optional[str] = None, **kwargs: Any) -> str:
        """Caches a module's prompt/messages/system/tools; pass the returned name as ``cached_content``."""
        request = self.build_request(module, uploaded_file, **kwargs)
        return self.call_sdk(lambda: caching.create_cache(self.client, request, ttl, display_name))

    def delete_cache(self, name: str) -> None:
        self.call_sdk(lambda: self.client.caches.delete(name=name))
