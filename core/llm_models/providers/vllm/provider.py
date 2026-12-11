"""
vLLM provider: a self-hosted OpenAI-compatible server behind the neutral contract.

Configuration: ``VLLM_URL`` (default ``http://localhost:8000/v1``) and the
optional ``VLLM_KEY``.

Server requirements and caveats:

* Tools need the server started with ``--enable-auto-tool-choice`` and a
  ``--tool-call-parser``; tool_choice auto/none/required/named is standard.
* Reasoning text is read from the server's ``reasoning_content``/``reasoning``
  field, or from inline ``<think>`` tags. ``reasoning="none"`` (or 0) sends
  ``chat_template_kwargs={"enable_thinking": False}`` and any other value sends
  True; only models whose chat template honours the key are affected, and an
  explicit ``chat_template_kwargs`` option overrides it.
* A Pydantic class or JSON schema as ``structure`` becomes a json_schema
  response_format. Other guided decoding modes travel as ``provider_options``
  and land in the request's ``extra_body``. Which spelling applies depends on
  the server version: older servers take ``guided_regex``, ``guided_choice``,
  ``guided_grammar``, ``guided_json``, ``guided_decoding_backend``; newer ones
  take one ``structured_outputs`` object such as ``{"regex": "..."}``,
  ``{"choice": [...]}``, ``{"grammar": "..."}``, ``{"json_object": True}`` or
  ``{"structural_tag": "..."}``.
* Sampling extras are plain options as well: ``min_p``, ``repetition_penalty``,
  ``length_penalty``, ``min_tokens``, ``stop_token_ids``, ``skip_special_tokens``,
  ``truncate_prompt_tokens``, ``chat_template``, ``add_generation_prompt``,
  ``continue_final_message``, ``priority``, ``mm_processor_kwargs``.
"""

from typing import Any, Callable, Iterator, List, Optional, Union

from core.llm_models.base_provider import LLMProvider
from core.llm_models.capabilities import Capability
from core.llm_models.errors import LLMError
from core.llm_models.model_names import strip_provider_prefix
from core.llm_models.providers.openai_compat import (
    build_client, embed, parse_completion, stream_completion, translate_openai_error,
)
from core.llm_models.providers.vllm import server_api
from core.llm_models.providers.vllm.config import PROVIDER_NAME, resolve_api_key, resolve_base_url, server_root
from core.llm_models.providers.vllm.request_builder import VLLM_DIALECT, apply_thinking_toggle, build_kwargs
from core.llm_models.retry import call_with_retry
from core.llm_models.schemas import GenerationRequest, LLMResponse, MediaPart, ModelInfo, StreamEvent, Transcription
from core.modules.base import Base as BaseModule

DEFAULT_AUDIO_NAME: str = "audio"
DEFAULT_AUDIO_MIME: str = "application/octet-stream"


class VLLMProvider(LLMProvider):
    name = PROVIDER_NAME
    inline_reasoning_tags = True
    # Documents work by local conversion to text; transcription needs a Whisper-class model.
    capabilities = frozenset({
        Capability.CHAT, Capability.STREAMING, Capability.STRUCTURED_OUTPUT, Capability.TOOLS,
        Capability.REASONING, Capability.LOGPROBS, Capability.VISION, Capability.AUDIO_INPUT,
        Capability.VIDEO_INPUT, Capability.DOCUMENT_INPUT, Capability.EMBEDDINGS,
        Capability.TOKEN_COUNTING, Capability.MODEL_LISTING, Capability.TRANSCRIPTION,
    })

    def __init__(self, api_key: Optional[str], base: BaseModule):
        super().__init__(resolve_api_key(api_key), base)
        self.base_url = resolve_base_url()
        self.root = server_root(self.base_url)
        self.client = build_client(PROVIDER_NAME, self.api_key, self.base_url)

    def _generate(self, request: GenerationRequest) -> LLMResponse:
        completion = self.client.chat.completions.create(**build_kwargs(request))
        return parse_completion(completion, request, VLLM_DIALECT)

    def _stream(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        chunks = self.client.chat.completions.create(**build_kwargs(request))
        yield from stream_completion(chunks, request, VLLM_DIALECT)

    def translate_error(self, error: Exception) -> LLMError:
        return translate_openai_error(error, PROVIDER_NAME)

    def _call(self, operation: Callable[[], Any], description: str) -> Any:
        """Runs a non-generation request with the shared retry policy."""
        return call_with_retry(operation, translate=self.translate_error, description=f"{PROVIDER_NAME} {description}")

    def _target(self, model: Optional[str]) -> str:
        """The caller's model or the configured one: never a substitute the caller did not name."""
        return strip_provider_prefix(model or self.model_name)

    def embed_content(self, text: Union[str, List[str]], model: Optional[str] = None, dimensions: Optional[int] = None,
                      task_type: Optional[str] = None, **kwargs: Any) -> Union[List[float], List[List[float]]]:
        """Needs a server running a pooling/embedding model; ``task_type`` has no equivalent and is ignored."""
        target = self._target(model)
        return self._call(
            lambda: embed(self.client, target, text, dimensions=dimensions, task_type=task_type, **kwargs), "embed",
        )

    def _count_tokens(self, request: GenerationRequest) -> int:
        request = apply_thinking_toggle(request)
        return self._call(lambda: server_api.count_tokens(self.client, self.root, request), "tokenize")

    def list_models(self) -> List[ModelInfo]:
        return self._call(lambda: [server_api.to_model_info(m) for m in self.client.models.list()], "list models")

    def transcribe(self, audio: MediaPart, *, model: Optional[str] = None, language: Optional[str] = None,
                   **options: Any) -> Transcription:
        """Any other SDK transcription option (prompt, temperature, ...) passes through."""
        target = self._target(model)
        if language is not None:
            options = {"language": language, **options}
        file = (audio.name or DEFAULT_AUDIO_NAME, audio.to_bytes(), audio.mime_type or DEFAULT_AUDIO_MIME)
        result = self._call(
            lambda: self.client.audio.transcriptions.create(file=file, model=target, **options), "transcribe",
        )
        return server_api.to_transcription(result)

    def rerank(self, query: str, documents: List[str], model: Optional[str] = None, top_n: Optional[int] = None) -> List[dict]:
        """Orders documents by relevance to the query; needs a reranker model."""
        target = self._target(model)
        return self._call(lambda: server_api.rerank(self.client, self.root, target, query, documents, top_n), "rerank")

    def score(self, text_1: str, text_2: Union[str, List[str]], model: Optional[str] = None) -> List[float]:
        """Cross-encoder similarity of ``text_1`` against each entry of ``text_2``."""
        target = self._target(model)
        return self._call(lambda: server_api.score(self.client, self.root, target, text_1, text_2), "score")
