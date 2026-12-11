"""
OpenAI's non-chat modalities: image generation, speech and transcription.

The model is always the one the provider resolved from the caller (or its
own configured model): no endpoint has a default model here, because the HTTP
layer authorises and bills exactly the model it was asked for. The neutral
options are translated to the SDK's names; everything else in ``options``
(quality, background, instructions, timestamp granularities, ...) is passed
straight through.
"""

from typing import Any, List, Optional

from core.llm_models.errors import InvalidRequestError
from core.llm_models.providers.openai.client import PROVIDER_NAME
from core.llm_models.schemas import MediaPart, Transcription

DEFAULT_IMAGE_FORMAT: str = "png"
DEFAULT_VOICE: str = "alloy"
DEFAULT_SPEECH_FORMAT: str = "mp3"
DEFAULT_AUDIO_NAME: str = "audio"

SPEECH_MIME_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg", "opus": "audio/opus", "aac": "audio/aac",
    "flac": "audio/flac", "wav": "audio/wav", "pcm": "audio/pcm",
}
# The transcription endpoint detects the format from the file name's extension.
AUDIO_EXTENSIONS: dict[str, str] = {
    "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/mp4": "m4a", "audio/m4a": "m4a", "audio/x-m4a": "m4a",
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/webm": "webm",
    "audio/ogg": "ogg", "audio/flac": "flac", "video/mp4": "mp4", "video/webm": "webm",
}


def _set(options: dict[str, Any], **neutral: Any) -> dict[str, Any]:
    """Neutral options that were set, under the SDK's names; explicit SDK options win."""
    return {**{key: value for key, value in neutral.items() if value is not None}, **options}


def generate_image(client: Any, prompt: str, *, model: str, n: Optional[int] = None, size: Optional[str] = None,
                   **options: Any) -> List[MediaPart]:
    options = _set(options, model=model, n=n, size=size)
    result = client.images.generate(prompt=prompt, **options)
    mime_type = f"image/{getattr(result, 'output_format', None) or options.get('output_format') or DEFAULT_IMAGE_FORMAT}"
    images: List[MediaPart] = []
    for image in result.data or []:
        if image.b64_json:
            images.append(MediaPart(type="image", mime_type=mime_type, data=image.b64_json))
        elif image.url:
            # DALL-E returns short-lived URLs unless response_format="b64_json".
            images.append(MediaPart(type="image", mime_type=mime_type, url=image.url))
    return images


def synthesize_speech(client: Any, text: str, *, model: str, voice: Optional[str] = None,
                      format: Optional[str] = None, speed: Optional[float] = None, **options: Any) -> MediaPart:
    options = _set(options, model=model, voice=voice or DEFAULT_VOICE, response_format=format, speed=speed)
    audio_format = options.setdefault("response_format", DEFAULT_SPEECH_FORMAT)
    response = client.audio.speech.create(input=text, **options)
    return MediaPart.from_bytes(response.content, SPEECH_MIME_TYPES.get(audio_format, f"audio/{audio_format}"))


def audio_upload(audio: MediaPart) -> tuple:
    """The (filename, bytes, mime) tuple the SDK uploads as multipart form data."""
    if audio.data is None:
        raise InvalidRequestError("OpenAI transcription needs the audio as inline data.", provider=PROVIDER_NAME)
    mime_type = (audio.mime_type or "").lower()
    name = audio.name or f"{DEFAULT_AUDIO_NAME}.{AUDIO_EXTENSIONS.get(mime_type, DEFAULT_SPEECH_FORMAT)}"
    return name, audio.to_bytes(), mime_type or None


def transcribe(client: Any, audio: MediaPart, *, model: str, language: Optional[str] = None,
               **options: Any) -> Transcription:
    options = _set(options, model=model, language=language)
    result = client.audio.transcriptions.create(file=audio_upload(audio), **options)
    if isinstance(result, str):
        # Plain-text formats (text, srt, vtt) come back as a bare string.
        return Transcription(text=result)
    return Transcription(
        text=result.text,
        language=getattr(result, "language", None),
        duration_seconds=getattr(result, "duration", None),
        segments=[segment.model_dump() for segment in getattr(result, "segments", None) or []],
    )
