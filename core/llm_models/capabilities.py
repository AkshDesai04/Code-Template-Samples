"""
What a provider can do.

Each provider class declares the set it supports, which lets callers and the
HTTP layer answer "can this provider do X?" before spending a request on it.
Capabilities describe the provider's API; an individual model may support less.
"""

from enum import Enum


class Capability(str, Enum):
    CHAT = "chat"
    STREAMING = "streaming"
    STRUCTURED_OUTPUT = "structured_output"
    TOOLS = "tools"
    NATIVE_TOOLS = "native_tools"
    REASONING = "reasoning"
    PROMPT_CACHING = "prompt_caching"
    LOGPROBS = "logprobs"
    CITATIONS = "citations"

    VISION = "vision"
    DOCUMENT_INPUT = "document_input"
    AUDIO_INPUT = "audio_input"
    VIDEO_INPUT = "video_input"

    EMBEDDINGS = "embeddings"
    TOKEN_COUNTING = "token_counting"
    MODEL_LISTING = "model_listing"
    FILES = "files"

    IMAGE_GENERATION = "image_generation"
    SPEECH = "speech"
    TRANSCRIPTION = "transcription"
