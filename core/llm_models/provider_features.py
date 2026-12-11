"""
Capabilities a provider may or may not have.

Every method here raises UnsupportedFeatureError unless a provider overrides
it, so callers get one consistent failure for "this provider cannot do that"
and providers only write the methods they actually support.
"""

from typing import Any, ClassVar, List, Optional

from core.llm_models.capabilities import Capability
from core.llm_models.errors import UnsupportedFeatureError
from core.llm_models.judge import DEFAULT_JUDGE_RUBRIC, JUDGE_PROMPT_TEMPLATE, JudgeResult
from core.llm_models.request_resolver import resolve_request
from core.modules.base import Base
from core.llm_models.schemas import FileReference, GenerationRequest, MediaPart, ModelInfo, Transcription


class OptionalFeatures:
    name: ClassVar[str]
    capabilities: ClassVar[frozenset]

    @classmethod
    def supports(cls, capability: Capability) -> bool:
        return capability in cls.capabilities

    def unsupported(self, capability: Capability) -> UnsupportedFeatureError:
        """Builds the error for a capability this provider lacks."""
        return UnsupportedFeatureError(
            f"The '{self.name}' provider does not support {capability.value.replace('_', ' ')}.",
            provider=self.name,
        )

    # -- Token counting -------------------------------------------------

    def count_tokens(self, module: Any, uploaded_file: Any = None, **kwargs: Any) -> int:
        """Counts the input tokens a call would consume, without running it."""
        return self._count_tokens(self.build_request(module, uploaded_file, **kwargs))

    def _count_tokens(self, request: GenerationRequest) -> int:
        raise self.unsupported(Capability.TOKEN_COUNTING)

    # -- Discovery ------------------------------------------------------

    def list_models(self) -> List[ModelInfo]:
        raise self.unsupported(Capability.MODEL_LISTING)

    # -- Files API ------------------------------------------------------

    def upload_file(self, file_bytes: bytes, mime_type: str, name: str | None = None) -> FileReference:
        """Stores a file with the provider so later calls can reference it by id."""
        raise self.unsupported(Capability.FILES)

    def delete_file(self, file_id: str) -> None:
        raise self.unsupported(Capability.FILES)

    # -- Other modalities ----------------------------------------------
    #
    # ``model`` defaults to the provider's configured model: an adapter must
    # never substitute a model the caller did not name. The named options are
    # the neutral vocabulary; each adapter translates them to its SDK and
    # ignores the ones its API has no equivalent for. Anything in ``options``
    # is provider-specific and passed through.

    def generate_image(self, prompt: str, *, model: str | None = None, n: int | None = None,
                       size: str | None = None, **options: Any) -> List[MediaPart]:
        raise self.unsupported(Capability.IMAGE_GENERATION)

    def synthesize_speech(self, text: str, *, model: str | None = None, voice: str | None = None,
                          format: str | None = None, speed: float | None = None, **options: Any) -> MediaPart:
        raise self.unsupported(Capability.SPEECH)

    def transcribe(self, audio: MediaPart, *, model: str | None = None, language: str | None = None,
                   **options: Any) -> Transcription:
        raise self.unsupported(Capability.TRANSCRIPTION)

    # -- Evaluation -----------------------------------------------------

    def evaluate_response(self, input_prompt: str, generated_output: str, rubric: Optional[str] = None) -> JudgeResult:
        """Scores a response with the LLM-as-a-judge pattern."""
        judge = Base(
            prompt=JUDGE_PROMPT_TEMPLATE.format(
                input_prompt=input_prompt, generated_output=generated_output, rubric=rubric or DEFAULT_JUDGE_RUBRIC
            ),
            structure=JudgeResult,
            model=self.model_name,
        )
        # Resolved without the provider's module: its tools, history and limits are not the judge's.
        return self.generate_request(resolve_request(judge, default_model=self.model_name)).parsed
