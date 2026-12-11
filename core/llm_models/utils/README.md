# `core/llm_models/utils/`

Local media handling for providers: decoding PDFs and videos without any network call, and
adapting a media part to what a provider can accept.

Most chat APIs cannot read every kind of file. A PDF may need to become text, a video a set of
still frames. That conversion happens here, locally.

## Contents

- **`media_utils.py`**: three pure decoding functions, described below.
- **`media_adapt.py`**: the adaptation layer providers call, built on `media_utils.py`.
- **`__init__.py`**: one-line placeholder, no re-exports.

Logger name for `media_utils.py`: `MediaUtils`.

## `media_adapt.py`

A provider declares the media kinds its API accepts natively (a set drawn from `image`,
`audio`, `video`, `document`). `adapt_parts(parts, supported, provider)` then goes over a
message's content parts:

- A part of a supported kind is returned unchanged.
- A `document` with inline data whose type is `application/pdf` or text-like (`text/*`, JSON,
  XML, YAML, CSV, SQL, JavaScript) becomes a `TextPart` containing the extracted text.
- A `video` with inline data becomes sampled image frames, when `image` is supported.
- Anything else (a remote document URL, an office file, audio the provider cannot take)
  raises `UnsupportedFeatureError` before any request is sent.

Other helpers: `adapt_part()` for a single part and `is_text_like(mime_type)`.

Examples of the supported sets: Anthropic takes `image` and `document` natively; the OpenAI
Chat Completions dialect takes `image`, `audio` and `document`; vLLM takes `image`, `video` and
`audio`; Ollama takes `image`. Everything outside a set goes through `adapt_parts`.

## `media_utils.py`

Two of the three functions return the **OpenAI content-block shape**, which `media_adapt.py`
converts into neutral `MediaPart`s:

```python
{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
```

### `extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str`

Extracts text with `pypdf.PdfReader` (bounded by `MAX_PDF_PAGES` and `MAX_PDF_TEXT_CHARS`), concatenating every page separated by newlines,
and returns the stripped result. Empty input raises `ValueError`, a missing `pypdf` raises
`ImportError`, and any extraction failure is logged and raised as `RuntimeError`.

### `process_video_frames(video_bytes: bytes, frames_per_second: int = 1) -> List[dict]`

Samples frames from a video and returns them as a list of image content blocks.

Writes the bytes to a `NamedTemporaryFile` with suffix `.mp4`, opens it with
`cv2.VideoCapture`, seeks frame-by-frame at an interval of `fps / frames_per_second`,
JPEG-encodes each frame and base64-encodes it. The temp file is removed and the capture
released in a `finally` block, so both are cleaned up even on error.

Notes and caveats:

- Size cap is **512 MB** (`MAX_VIDEO_FILE_SIZE = 512 * 1024 * 1024`). Exceeding it raises
  `ValueError` stating the 512MB limit.
- If OpenCV cannot detect the frame rate it assumes **30 fps**.
- Unreadable frames are skipped silently.
- At the default 1 fps a ten-minute video yields ~600 images. Nothing here caps the
  frame count, so long videos will blow through context limits and cost. Trim the clip first.
- Requires `opencv-python-headless`, the heaviest dependency in the project. `cv2` and `pypdf`
  are imported inside `try/except`, so importing this module works without them; the
  functions raise `ImportError` when called.

### `encode_image_base64(image_bytes: bytes, mime_type: str) -> dict`

Wraps image bytes into a single content block as a `data:` URL. The `mime_type` is used
verbatim, so pass a real one (`image/png`, `image/jpeg`): it is not sniffed or validated.

## Who calls this

`media_adapt.adapt_parts` is called by the Anthropic, Ollama, OpenAI Responses and
`openai_compat` (OpenAI Chat Completions, vLLM, Perplexity) message builders, so each of them
converts and rejects media the same way. Gemini handles media in its own `media_handler.py`. `upload_media` no longer dispatches on MIME type: the default
(`LLMProvider.upload_media`) wraps the bytes in an inline `MediaPart`, and Gemini overrides it to
use its Files API in API-key mode.

## Dependencies

`opencv-python-headless`, `numpy`, `pypdf`. All pinned in the root `requirements.txt`.
