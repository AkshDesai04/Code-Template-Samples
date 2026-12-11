"""
OpenAI provider: Chat Completions and the Responses API behind the neutral contract.

model_rules decides which API serves a call and adapts the request to the
model; chat (via openai_compat) and responses_api do the rest.
"""

from typing import Any, Callable, Iterator, List, Optional, Union

from utils.logging import get_logger
from core.llm_models.base_provider import LLMProvider
from core.llm_models.capabilities import Capability
from core.llm_models.errors import LLMError
from core.llm_models.model_names import strip_provider_prefix
from core.llm_models.providers.openai import chat, media_api, resources, responses_api
from core.llm_models.providers.openai.client import PROVIDER_NAME, build_client, resolve_api_key
from core.llm_models.providers.openai.errors import is_not_chat_model_error, translate_error
from core.llm_models.providers.openai.model_rules import RESPONSES, adapt_request, select_api
from core.llm_models.providers.openai_compat import embed
from core.llm_models.retry import call_with_retry
from core.llm_models.schemas import (
    FileReference, GenerationRequest, LLMResponse, MediaPart, ModelInfo, StreamEvent, Transcription,
)
from core.modules.base import Base as BaseModule

logger = get_logger("OpenAIProvider")


class OpenAIProvider(LLMProvider):
    name = PROVIDER_NAME
    # Video is supported by sampling frames locally.
    capabilities = frozenset({
        Capability.CHAT, Capability.STREAMING, Capability.STRUCTURED_OUTPUT, Capability.TOOLS,
        Capability.NATIVE_TOOLS, Capability.REASONING, Capability.PROMPT_CACHING, Capability.LOGPROBS,
        Capability.CITATIONS, Capability.VISION, Capability.DOCUMENT_INPUT, Capability.AUDIO_INPUT,
        Capability.VIDEO_INPUT, Capability.EMBEDDINGS, Capability.TOKEN_COUNTING, Capability.MODEL_LISTING,
        Capability.FILES, Capability.IMAGE_GENERATION, Capability.SPEECH, Capability.TRANSCRIPTION,
    })

    def __init__(self, api_key: Optional[str], base: BaseModule):
        super().__init__(resolve_api_key(api_key), base)
        self.client = build_client(self.api_key)

    # -- Generation -----------------------------------------------------

    def _generate(self, request: GenerationRequest) -> LLMResponse:
        api, request = select_api(request), adapt_request(request)
        if api == RESPONSES:
            return responses_api.generate(self.client, request)
        try:
            return chat.generate(self.client, request)
        except Exception as error:
            self._raise_unless_responses_only(error, request)
        return responses_api.generate(self.client, request)

    def _stream(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        api, request = select_api(request), adapt_request(request)
        if api == RESPONSES:
            yield from responses_api.stream_events(responses_api.open_stream(self.client, request), request)
            return
        try:
            chunks = chat.open_stream(self.client, request)
        except Exception as error:
            self._raise_unless_responses_only(error, request)
            yield from responses_api.stream_events(responses_api.open_stream(self.client, request), request)
            return
        yield from chat.stream_events(chunks, request)

    def _raise_unless_responses_only(self, error: Exception, request: GenerationRequest) -> None:
        """
        A safety net for models the pricing table does not yet mark as
        Responses-only: Chat Completions rejects them, so retry once there.
        """
        if not is_not_chat_model_error(error):
            raise error
        logger.warning(f"'{request.model}' is not served by Chat Completions; retrying on the Responses API.")

    def translate_error(self, error: Exception) -> LLMError:
        return translate_error(error)

    def _count_tokens(self, request: GenerationRequest) -> int:
        """Counted by the Responses API endpoint, whichever API would serve the call."""
        request = adapt_request(request)
        return self._call(lambda: responses_api.count_tokens(self.client, request), "count tokens")

    # -- Optional features ----------------------------------------------

    def embed_content(self, text: Union[str, List[str]], model: Optional[str] = None, dimensions: Optional[int] = None,
                      task_type: Optional[str] = None, **kwargs: Any) -> Union[List[float], List[List[float]]]:
        """``dimensions`` shortens the vectors on text-embedding-3 models; ``task_type`` has no equivalent."""
        target = self._target(model)
        return self._call(
            lambda: embed(self.client, target, text, dimensions=dimensions, task_type=task_type, **kwargs),
            f"{target} embed",
        )

    def list_models(self) -> List[ModelInfo]:
        return self._call(lambda: resources.list_models(self.client), "list models")

    def upload_file(self, file_bytes: bytes, mime_type: str, name: Optional[str] = None,
                    purpose: str = resources.DEFAULT_FILE_PURPOSE) -> FileReference:
        return self._call(lambda: resources.upload_file(self.client, file_bytes, mime_type, name, purpose), "upload file")

    def delete_file(self, file_id: str) -> None:
        self._call(lambda: resources.delete_file(self.client, file_id), "delete file")

    # The model is the caller's or the configured one, never a substitute: the
    # HTTP layer authorises and bills exactly the model it was asked for.

    def _target(self, model: Optional[str]) -> str:
        return strip_provider_prefix(model or self.model_name)

    def generate_image(self, prompt: str, *, model: Optional[str] = None, n: Optional[int] = None,
                       size: Optional[str] = None, **options: Any) -> List[MediaPart]:
        target = self._target(model)
        return self._call(
            lambda: media_api.generate_image(self.client, prompt, model=target, n=n, size=size, **options),
            "generate image",
        )

    def synthesize_speech(self, text: str, *, model: Optional[str] = None, voice: Optional[str] = None,
                          format: Optional[str] = None, speed: Optional[float] = None, **options: Any) -> MediaPart:
        target = self._target(model)
        return self._call(lambda: media_api.synthesize_speech(
            self.client, text, model=target, voice=voice, format=format, speed=speed, **options,
        ), "synthesize speech")

    def transcribe(self, audio: MediaPart, *, model: Optional[str] = None, language: Optional[str] = None,
                   **options: Any) -> Transcription:
        target = self._target(model)
        return self._call(
            lambda: media_api.transcribe(self.client, audio, model=target, language=language, **options), "transcribe",
        )

    def _call(self, operation: Callable[[], Any], description: str) -> Any:
        """Gives the auxiliary endpoints the same retry and error policy as generation."""
        return call_with_retry(operation, translate=self.translate_error, description=f"{PROVIDER_NAME} {description}")
