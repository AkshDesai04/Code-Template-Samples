"""
Image generation, speech synthesis and transcription.

The model is always the one the caller named, or the provider's configured
model: never a hidden default, because the HTTP layer authorises (and bills)
exactly the model it was asked for. A name starting with "imagen" goes to the
Imagen ``generate_images`` endpoint; any other name is treated as a native
image output model and called through generate_content with IMAGE in
``response_modalities``.

Neutral options are translated where Gemini has an equivalent and ignored
(debug log) where it has none. Native-model, speech and transcription calls run
through ``generate_request``, so they share retries, error translation and cost
tracking with chat.
"""

import io
import math
import re
import wave
from typing import TYPE_CHECKING, Any, Optional

from google.genai import types

from utils.logging import get_logger
from core.llm_models.errors import EmptyResponseError
from core.llm_models.model_names import strip_provider_prefix
from core.llm_models.schemas import GenerationRequest, LLMResponse, MediaPart, Message, TextPart, Transcription

logger = get_logger("GeminiMediaGeneration")

IMAGEN_PREFIX: str = "imagen"
DEFAULT_VOICE: str = "Kore"
DEFAULT_IMAGE_MIME: str = "image/png"
IMAGE_MODALITIES: list[str] = ["TEXT", "IMAGE"]
AUDIO_MODALITIES: list[str] = ["AUDIO"]
TRANSCRIBE_PROMPT: str = "Transcribe this audio verbatim. Reply with the transcript only."
LANGUAGE_HINT: str = " The speech is in {language}."
PROVIDER_NAME: str = "google"

# Gemini sizes images by aspect ratio, not pixels. A neutral "WIDTHxHEIGHT"
# (or a ratio such as "16:9") maps only when it reduces to a ratio both Imagen
# and the native image models accept; anything else is ignored.
SUPPORTED_ASPECT_RATIOS: frozenset = frozenset({"1:1", "3:4", "4:3", "9:16", "16:9"})
SIZE_PATTERN = re.compile(r"^\s*(\d+)\s*[x:]\s*(\d+)\s*$", re.IGNORECASE)

# Gemini TTS returns raw 16-bit mono PCM ("audio/L16;codec=pcm;rate=24000").
PCM_MIME_PREFIX: str = "audio/l16"
PCM_RATE_PATTERN = re.compile(r"rate=(\d+)")
DEFAULT_PCM_RATE: int = 24000
PCM_SAMPLE_WIDTH: int = 2
PCM_CHANNELS: int = 1
WAV_MIME_TYPE: str = "audio/wav"

if TYPE_CHECKING:
    from core.llm_models.providers.gemini.provider import GeminiProvider


def target_model(provider: "GeminiProvider", model: Optional[str]) -> str:
    """The caller's model, else the configured one; never a substitute."""
    return strip_provider_prefix(model or provider.model_name)


def aspect_ratio(size: Optional[str]) -> Optional[str]:
    """Maps a neutral size onto a supported aspect ratio, or None when there is no faithful one."""
    match = SIZE_PATTERN.match(size or "")
    if not match or not int(match.group(1)) or not int(match.group(2)):
        if size:
            logger.debug(f"Gemini has no equivalent for image size '{size}'; ignoring it.")
        return None
    width, height = int(match.group(1)), int(match.group(2))
    divisor = math.gcd(width, height)
    ratio = f"{width // divisor}:{height // divisor}"
    if ratio not in SUPPORTED_ASPECT_RATIOS:
        logger.debug(f"Image size '{size}' ({ratio}) is not a Gemini aspect ratio; ignoring it.")
        return None
    return ratio


def _single_turn(provider: "GeminiProvider", model: str, parts: list[Any], module_name: str,
                 options: dict) -> LLMResponse:
    request = GenerationRequest(
        model=model, messages=[Message(role="user", content=parts)], module_name=module_name, options=options,
    )
    return provider.generate_request(request)


def generate_image(provider: "GeminiProvider", prompt: str, *, model: Optional[str] = None, n: Optional[int] = None,
                   size: Optional[str] = None, **options: Any) -> list[MediaPart]:
    """``options`` are GenerateImagesConfig fields for Imagen, GenerateContentConfig fields otherwise."""
    target, ratio = target_model(provider, model), aspect_ratio(size)
    if not target.lower().startswith(IMAGEN_PREFIX):
        if n is not None:
            logger.debug("Gemini native image models return one image per call; ignoring n.")
        defaults: dict[str, Any] = {"response_modalities": IMAGE_MODALITIES}
        if ratio:
            defaults["image_config"] = types.ImageConfig(aspect_ratio=ratio)
        return _single_turn(provider, target, [TextPart(text=prompt)], "ImageGeneration", {**defaults, **options}).media

    neutral = {"number_of_images": n, "aspect_ratio": ratio}
    config = types.GenerateImagesConfig(**{**{k: v for k, v in neutral.items() if v is not None}, **options})
    response = provider.call_sdk(
        lambda: provider.client.models.generate_images(model=target, prompt=prompt, config=config)
    )
    return [
        MediaPart.from_bytes(generated.image.image_bytes, generated.image.mime_type or DEFAULT_IMAGE_MIME)
        for generated in response.generated_images or []
        if generated.image is not None and generated.image.image_bytes
    ]


def pcm_to_wav(media: MediaPart) -> MediaPart:
    """Wraps raw PCM in a WAV header so the audio plays anywhere."""
    if not (media.mime_type or "").lower().startswith(PCM_MIME_PREFIX):
        return media
    rate = PCM_RATE_PATTERN.search(media.mime_type)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(PCM_CHANNELS)
        wav.setsampwidth(PCM_SAMPLE_WIDTH)
        wav.setframerate(int(rate.group(1)) if rate else DEFAULT_PCM_RATE)
        wav.writeframes(media.to_bytes())
    return MediaPart.from_bytes(buffer.getvalue(), WAV_MIME_TYPE)


def synthesize_speech(provider: "GeminiProvider", text: str, *, model: Optional[str] = None,
                      voice: Optional[str] = None, format: Optional[str] = None, speed: Optional[float] = None,
                      language: Optional[str] = None, **options: Any) -> MediaPart:
    """Gemini TTS has no format or speed control; its PCM output is always wrapped as WAV."""
    if format is not None or speed is not None:
        logger.debug("Gemini TTS has no output format or speed setting; ignoring them.")
    speech = types.SpeechConfig(
        voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice or DEFAULT_VOICE)),
        language_code=language,
    )
    options = {"response_modalities": AUDIO_MODALITIES, "speech_config": speech, **options}
    response = _single_turn(provider, target_model(provider, model), [TextPart(text=text)], "SpeechSynthesis", options)
    if not response.media:
        raise EmptyResponseError("Gemini returned no audio.", provider=PROVIDER_NAME)
    return pcm_to_wav(response.media[0])


def transcribe(provider: "GeminiProvider", audio: MediaPart, *, model: Optional[str] = None,
               language: Optional[str] = None, prompt: str = TRANSCRIBE_PROMPT, **options: Any) -> Transcription:
    """Audio understanding through generate_content: Gemini has no dedicated speech-to-text endpoint."""
    instruction = prompt + (LANGUAGE_HINT.format(language=language) if language else "")
    parts = [audio, TextPart(text=instruction)]
    response = _single_turn(provider, target_model(provider, model), parts, "Transcription", options)
    return Transcription(text=response.text.strip(), language=language)
