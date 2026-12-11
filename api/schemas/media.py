"""
Request bodies for embeddings, image generation and speech synthesis.

Only option names every provider adapter is expected to understand are
exposed, each bounded; nothing else reaches the provider.
"""

from typing import Annotated, Literal

from pydantic import Field

from api.schemas.chat import ModelName
from api.schemas.content import StrictModel

MAX_EMBEDDING_INPUT_CHARS: int = 100_000
MAX_HARD_EMBEDDING_INPUTS: int = 4096
MAX_EMBEDDING_DIMENSIONS: int = 16_384
MAX_IMAGE_PROMPT_CHARS: int = 32_000
MAX_SPEECH_CHARS: int = 10_000
IMAGE_SIZE_PATTERN: str = r"^[0-9]{2,5}x[0-9]{2,5}$"
OPTION_TOKEN_PATTERN: str = r"^[A-Za-z0-9_.:-]{1,64}$"

EmbeddingText = Annotated[str, Field(min_length=1, max_length=MAX_EMBEDDING_INPUT_CHARS)]


class EmbeddingsRequest(StrictModel):
    model: ModelName
    input: EmbeddingText | list[EmbeddingText] = Field(union_mode="left_to_right")
    dimensions: int | None = Field(default=None, ge=1, le=MAX_EMBEDDING_DIMENSIONS)
    task_type: str | None = Field(default=None, pattern=OPTION_TOKEN_PATTERN)


class ImageGenerationRequest(StrictModel):
    model: ModelName
    prompt: str = Field(min_length=1, max_length=MAX_IMAGE_PROMPT_CHARS)
    n: int = Field(default=1, ge=1)
    size: str | None = Field(default=None, pattern=IMAGE_SIZE_PATTERN)


class SpeechRequest(StrictModel):
    model: ModelName
    input: str = Field(min_length=1, max_length=MAX_SPEECH_CHARS)
    voice: str | None = Field(default=None, pattern=OPTION_TOKEN_PATTERN)
    format: Literal["mp3", "wav", "opus", "aac", "flac", "pcm"] | None = None
    speed: float | None = Field(default=None, ge=0.25, le=4.0)
