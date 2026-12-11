# LLM-Project-Template

A Python template for applications that call large language models. It puts Google Gemini,
OpenAI, Anthropic, Ollama, vLLM and Perplexity behind one provider-neutral interface, with
fallback chains, streaming, structured output, tool use, attachments and cost tracking. It also
ships a FastAPI service that exposes the same core over HTTP, and a set of infrastructure
utilities (secrets, logging, parallel execution, databases, document conversion).

There are two ways to use it:

- **From Python.** Describe a call as a prompt module (a Pydantic class), hand it to the router.
- **Over HTTP.** Run `uvicorn api.main:app` and call `/v1/chat` and friends.

Contents: [Quick start](#quick-start) | [Using the core from Python](#using-the-core-from-python) |
[HTTP API](#http-api) | [Provider support](#provider-support) | [Configuration](#configuration) |
[Security](#security) | [Testing](#testing) | [Docker](#docker) | [Project layout](#project-layout) |
[Architectural rules](#architectural-rules) | [Upgrading and behaviour changes](#upgrading-and-behaviour-changes) |
[Not covered](#not-covered)

## Quick start

CI runs on Python 3.11 and 3.12; the Docker image uses 3.12.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # Windows: copy .env.example .env
```

Edit `.env`: set the provider key or keys you will use (for example `GEMINI_KEY`), and give the
API a client key. Generate one with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Put the output in `API_KEYS=`. Client keys must be at least 16 characters. `.env.example` sets
`ENVIRONMENT=development`, which lets any model be called. Start the server:

```bash
uvicorn api.main:app --port 8000
```

Call it:

```bash
export API_KEY=<the key you generated>

curl -s http://localhost:8000/v1/chat \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "gemini/gemini-2.5-flash", "prompt": "Say hello in French."}'
```

The reply is a JSON `LLMResponse` (`text`, `usage`, `finish_reason`, `model`, `provider`, and
`parsed`, `tool_calls`, `citations`, `reasoning` when present). Streaming:

```bash
curl -N http://localhost:8000/v1/chat \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "gemini/gemini-2.5-flash", "prompt": "Count to five.", "stream": true}'
```

```
event: text
data: {"text":"1, "}

event: text
data: {"text":"2, "}

...

event: done
data: {"response":{...},"usage":{...}}
```

With `ENVIRONMENT=development`, the interactive API docs are at `http://localhost:8000/docs`.

## Using the core from Python

Everything goes through `core/llm_models/router.py`. A call is described by a prompt module, a
subclass (or instance) of `core.modules.base.Base`. Models are named `provider/model`, for
example `gemini/gemini-2.5-flash`, `openai/gpt-4o-mini`, `anthropic/claude-sonnet-4-6`,
`ollama/qwen3.5:2b`, `vllm/<served model name>`, `perplexity/sonar`.

Module-level helpers in `router.py` use a shared `ModelRouter`:

| Function | Returns |
|---|---|
| `model_response(module, uploaded_file=None, **kwargs)` (alias `router_response`) | The parsed object when `structure` is set, otherwise the text. `[value, reasoning]` when `return_reasoning` is true, a generator when `stream` is true, and the full `LLMResponse` when the model answered only with tool calls. |
| `generate(module, uploaded_file=None, **kwargs)` | The full `LLMResponse`. |
| `stream(module, uploaded_file=None, **kwargs)` | An iterator of `StreamEvent`. |
| `upload_media(module, file_bytes, mime_type)` | An attachment to pass as `uploaded_file`. |
| `embed_content(module, input_content, **kwargs)` | One vector, or a list of vectors. |
| `evaluate_response(module, input_prompt, generated_output, rubric=None)` | A `JudgeResult` (LLM as judge). |

`ModelRouter` has the same methods, plus `count_tokens(module)` and `provider_for(module)`, which
returns the provider object for capabilities the router does not wrap (`list_models`,
`upload_file`, `generate_image`, ...). Pass module instances, not classes.

### A single prompt

```python
from core.modules.base import Base
from core.llm_models.router import model_response, generate


class Greeting(Base):
    prompt: str = "Say hello in French."
    model: str = "gemini/gemini-2.5-flash"
    models: list[str] = []          # no fallbacks


print(model_response(Greeting()))   # str

response = generate(Greeting())     # LLMResponse
print(response.text, response.usage.output_tokens, response.finish_reason)
```

### Structured output

```python
from typing import Any
from pydantic import BaseModel
from core.modules.base import Base
from core.llm_models.router import model_response


class Capital(BaseModel):
    country: str
    capital: str


class CapitalPrompt(Base):
    prompt: str = "What is the capital of France?"
    model: str = "openai/gpt-4o-mini"
    models: list[str] = []
    structure: Any = Capital


result = model_response(CapitalPrompt())   # a Capital instance
```

`structure` may be a Pydantic class (validated result), a JSON-schema `dict` (returned as plain
data), or any other truthy value meaning "give me JSON". The result is also on
`LLMResponse.parsed`. Output that does not match raises `StructuredOutputError`, which is
retryable.

### Tools with a callable

```python
from core.modules.base import Base
from core.llm_models.router import generate


def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"Sunny in {city}"


module = Base(
    prompt="What is the weather in Paris?",
    model="openai/gpt-4o-mini",
    models=[],
    tools=[get_weather],
)
print(generate(module).text)
```

Entries in `tools` may be a `ToolDefinition`, a Python function (declared from its signature and
docstring, and executed automatically in a loop of at most `max_tool_rounds` rounds), a Pydantic
model class (declared from its schema), or anything else, which is passed to the provider as a
native tool (web search, code execution, ...). If any requested tool has no local function, the
loop stops and the response comes back with `tool_calls` and `finish_reason == "tool_calls"` for
you to handle. A tool that raises is reported to the model as an error result instead of aborting
the call. Usage from every round is summed.

### Streaming

```python
from core.modules.base import Base
from core.llm_models.router import stream

module = Base(prompt="Write a haiku about rivers.", model="anthropic/claude-sonnet-4-6", models=[])

for event in stream(module):
    if event.type == "text":
        print(event.text, end="", flush=True)
    elif event.type == "done":
        print("\n", event.response.usage)
```

Event types are `text`, `reasoning`, `tool_call`, `citation`, `usage` and `done`; `done` is always
last and carries the assembled `LLMResponse`. Fallback applies until the first event arrives.
Once output has started it is never retried, because that would duplicate it.

### Multi-turn conversations

```python
from core.modules.base import Base
from core.llm_models.router import generate
from core.llm_models.schemas import Message

MODEL = "gemini/gemini-2.5-flash"
history = [Message(role="user", content="My name is Ada.")]

reply = generate(Base(model=MODEL, models=[], messages=history))
history += [reply.message, Message(role="user", content="What is my name?")]
print(generate(Base(model=MODEL, models=[], messages=history)).text)
```

Append `reply.message` rather than rebuilding the assistant turn: it carries the provider's own
representation (thinking blocks, thought signatures, reasoning items), which reasoning models
need back when a conversation includes tool calls. If `prompt` is also set, it is appended as a
final user turn. `system` messages in `messages` are merged into the system prompt.

### Attachments

```python
from core.modules.base import Base
from core.llm_models.router import model_response, upload_media
from utils.io import get_file

module = Base(prompt="Summarise this document.", model="gemini/gemini-2.5-flash", models=[])
media = upload_media(module, get_file("report.pdf"), "application/pdf")
print(model_response(module, uploaded_file=media))
```

`upload_media` returns a `MediaPart` (inline base64 by default; Gemini in API-key mode uploads to
its Files API). `uploaded_file` also accepts a list, and, for older call sites, extracted text,
OpenAI-style `image_url` dicts, raw image bytes or an SDK file object. Media a provider cannot
take natively is converted locally where possible (a PDF or text file becomes text, a video
becomes sampled frames) and otherwise rejected with `UnsupportedFeatureError` before anything is
sent. Build a `MediaPart` yourself with `MediaPart.from_bytes(data, mime_type)`, or point at a
remote file with `MediaPart(type="image", url="https://...")`.

### Fallback chain

```python
from core.modules.base import Base
from core.llm_models.router import model_response

module = Base(
    prompt="Explain TCP slow start in two sentences.",
    model="anthropic/claude-sonnet-4-6",                       # tried first
    models=["openai/gpt-4o-mini", "gemini/gemini-2.5-flash"],  # then these, in order
)
print(model_response(module))
```

The chain is `model` followed by `models`. Each failed model is recorded as a zero-cost
`(failed)` row by the cost tracker. With a single model the provider's own error is raised;
with more, `AllModelsFailedError` is raised (its `__cause__` is the last error). Errors are
`LLMError` subclasses (`RateLimitError`, `AuthenticationError`, `InvalidRequestError`,
`UnsupportedFeatureError`, ...) whatever SDK sits underneath.

Note that `Base.models` defaults to three Gemini models. A module that sets `model` but not
`models` therefore falls back to Gemini, which needs `GEMINI_KEY`. Set `models=[]` to opt out.
The chain is not de-duplicated.

### Other capabilities

```python
from core.llm_models.router import router, embed_content
from core.modules.base import Base

module = Base(model="openai/text-embedding-3-small", models=[])
vector = embed_content(module, "hello world")               # list[float]
count = router.count_tokens(Base(prompt="hi", model="gemini/gemini-2.5-flash", models=[]))

provider = router.provider_for(Base(model="openai/gpt-4o-mini", models=[]))
for info in provider.list_models():
    print(info.id)
```

## HTTP API

Served by `api/`; details, request fields, the error format and the settings are in
[`api/README.md`](api/README.md).

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness, unauthenticated. |
| `GET /ready` | Configuration readiness (never calls a provider). |
| `GET /v1/providers` | Providers and their declared capabilities. |
| `GET /v1/models?provider=` | A provider's model list. |
| `POST /v1/chat` | Generation, JSON or Server-Sent Events. |
| `POST /v1/chat/upload` | Generation with uploaded files (multipart). |
| `POST /v1/tokens/count` | Count input tokens without generating. |
| `POST /v1/embeddings` | Embeddings. |
| `POST /v1/images/generations` | Image generation. |
| `POST /v1/audio/speech` | Speech synthesis. |
| `POST /v1/audio/transcriptions` | Transcription. |
| `POST /v1/files`, `DELETE /v1/files/{provider}/{file_id}` | Provider Files API. |

Authentication is `Authorization: Bearer <key>` or `X-API-Key: <key>`. The API never executes
tools: a response containing `tool_calls` goes back to the client.

## Provider support

What each provider class declares in its `capabilities` set (the same list `GET /v1/providers`
returns). A capability describes the provider's API; an individual model may support less.

| Capability | Gemini | OpenAI | Anthropic | Ollama | vLLM | Perplexity |
|---|---|---|---|---|---|---|
| Chat | yes | yes | yes | yes | yes | yes |
| Streaming | yes | yes | yes | yes | yes | yes |
| Structured output | yes | yes | yes | yes | yes | yes |
| Tools (function calling) | yes | yes | yes | yes | yes (a) | - |
| Native tools | yes | yes | yes | yes | - | - |
| Reasoning | yes | yes | yes | yes | yes | yes (b) |
| Prompt caching | yes (c) | yes (c) | yes (c) | - | - | - |
| Logprobs | yes | yes | - | yes | yes | - |
| Citations | yes | yes | yes | - | - | yes |
| Vision | yes | yes | yes | yes | yes | yes |
| Document input | yes | yes | yes | yes (d) | yes (d) | yes (d) |
| Audio input | yes | yes | - | - | yes | - |
| Video input | yes | yes (e) | - | yes (e) | yes | - |
| Embeddings | yes | yes | - | yes | yes | - |
| Token counting | yes | yes | yes | - | yes | - |
| Model listing | yes | yes | yes | yes | yes | - |
| Files API | yes (f) | yes | yes | - | - | - |
| Image generation | yes | yes | - | - | - | - |
| Speech | yes | yes | - | - | - | - |
| Transcription | yes | yes | - | - | yes (g) | - |

- (a) The vLLM server must be started with `--enable-auto-tool-choice` and a `--tool-call-parser`.
- (b) Perplexity's `reasoning` setting only has effect on its deep-research model; the
  sonar-reasoning models think inline and the thinking is split into `reasoning`.
- (c) Gemini: explicit caches via `GeminiProvider.create_cache()` and the `cached_content` field
  (implicit caching is automatic). OpenAI: automatic, `cache_key` sets `prompt_cache_key`.
  Anthropic: `cache_prompt=True` or a TTL (`"5m"`, `"1h"`).
- (d) PDFs and text-like files are converted to text locally.
- (e) Videos are sampled into image frames locally (about one frame per second, no cap on the
  count, so long videos are expensive).
- (f) Gemini Files API needs an API key; with Vertex AI (`GEMINI_KEY_TYPE=SERVICE_ACC_JSON`)
  files go inline or via Cloud Storage and `upload_file` raises `UnsupportedFeatureError`.
- (g) Needs a Whisper-class model on the server.

Provider notes:

- **Gemini** (`gemini/`, canonical key `google`): Developer API key or Vertex AI service account,
  chosen by `GEMINI_KEY_TYPE`. Images use Imagen (`imagen*` names) or native image models;
  `*tts*` models for speech. Only the first candidate is returned. Default embedding size is
  1536 dimensions.
- **OpenAI** (`openai/`): the Responses API or Chat Completions is chosen per model
  (`openai/model_rules.py`); native tools force Responses, and
  `provider_options={"api": "responses"}` or `"chat_completions"` overrides. Reasoning models
  (`o1`, `o3`, `o4`, `gpt-5`) have sampling parameters stripped. Supports `OPENAI_BASE_URL`,
  `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID`.
- **Anthropic** (`anthropic/`): Messages API with the `anthropic` 2.x SDK. `temperature`, `top_p`,
  `top_k`, `seed` and the penalties are never sent (the current API version rejects them).
  `max_tokens` defaults to 16,000 (64,000 when streaming) because the API requires one. Beta
  features go through `provider_options={"betas": [...]}`.
- **Ollama** (`ollama/`): local server or Ollama Cloud. Only inline media is accepted. Missing
  models are not pulled unless `OLLAMA_AUTO_PULL` is set; `pull_model()` and `running_models()`
  are available on the provider.
- **vLLM** (`vllm/`): any OpenAI-compatible vLLM server. Guided decoding and other server
  options go through `provider_options`. The provider also offers `rerank()` and `score()`.
- **Perplexity** (`perplexity/`): Sonar models with web search; citations arrive in
  `LLMResponse.citations`. Search options (`search_mode`, ...) go through `provider_options`.

Per-provider file layout and the contract for adding one are in
[`core/llm_models/providers/README.md`](core/llm_models/providers/README.md).

## Configuration

Copy [`.env.example`](.env.example) to `.env`; every variable is documented there, with its
default. Summary of the groups:

| Group | Variables |
|---|---|
| Secret source | `KEY_LOCATION` (`LOCAL` reads `.env`, `AWS_SM` reads AWS Secrets Manager), `SECRET_NAME`, `AWS_REGION` |
| Gemini | `GEMINI_KEY_TYPE`, `GEMINI_KEY`, `GEMINI_SERVICE_ACCOUNT_FILE` / `GEMINI_SERVICE_ACCOUNT_JSON`, `GEMINI_PROJECT`, `GEMINI_LOCATION` |
| Other providers | `OPEN_AI_KEY`, `OPENAI_BASE_URL`, `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID`, `ANTHROPIC_KEY`, `PERPLEXITY_KEY`, `OLLAMA_URL`, `OLLAMA_KEY`, `OLLAMA_AUTO_PULL`, `VLLM_URL`, `VLLM_KEY` |
| HTTP API | `ENVIRONMENT`, `API_KEYS`, `ALLOWED_MODELS`, limits, escape hatches, CORS (see [`api/README.md`](api/README.md)) |
| Logging and cost | `LOGGING_MODE`, `LOGGING_LEVEL`, `COST_HISTORY_LIMIT` |
| Storage | `DATABASE_URL`, `SQLITE_URL`, `POSTGRES_URL`, `MYSQL_URL`, `AWS_S3_BUCKET` and AWS credentials |

Credentials are read through `utils.env.get_secret`, so with `KEY_LOCATION=AWS_SM` they come from
Secrets Manager instead of `.env`. The OpenAI key is named `OPEN_AI_KEY`.

Per-call behaviour is set on the module. Every `Base` field left at `None` is not sent, so the
provider's default applies; see [`core/modules/README.md`](core/modules/README.md).

Costs are computed from [`assets/model_pricing.csv`](assets/README.md) and summarised at process
exit. A model missing from the CSV still works and is reported at $0.00.

## Security

Read this before exposing the API beyond your own machine.

- **Fails closed.** An unset `ENVIRONMENT` means production. The server refuses to start without
  `API_KEYS` (at least 16 characters each) unless `API_AUTH_DISABLED=true`, and that flag is
  refused outright in production. Outside development an empty `ALLOWED_MODELS` denies every
  model. `GET /ready` reports which of these checks pass.
- **Never deploy with `ENVIRONMENT=development` or `API_AUTH_DISABLED=true`.** Development
  allows every model and, with auth disabled, leaves every endpoint open to anyone who can
  reach the port.
- **Spend and size limits.** `MAX_OUTPUT_TOKENS` caps (and defaults) `max_tokens`; message,
  tool, candidate, embedding and image counts are bounded; the request body, each upload and the
  number of files are capped. Timeout and retry counts are set by the server, not the client.
- **Rate limiting is per process.** It is an in-memory token bucket per API key. With several
  workers or replicas, each enforces the limit separately, so use a shared limiter or the
  gateway in front for scaled-out deployments.
- **TLS is not handled here.** The service speaks plain HTTP, so terminate TLS in front of it.
  The HSTS header is added in production only and does not replace that.
- **Escape-hatch flags** are off by default and should stay off unless every key holder is
  trusted: `ALLOW_PROVIDER_OPTIONS` (provider-specific arguments, with a denylist of keys that
  could redirect traffic or change credentials), `ALLOW_NATIVE_TOOLS` (provider-native tools,
  some of which make the provider fetch URLs), `ALLOW_REMOTE_MEDIA_URLS` (the provider fetches
  client-supplied URLs). URLs must be `https` with a public host, but the check is lexical and
  does not resolve names. Ollama refuses all remote media regardless.
- **Uploaded provider files have no per-key ownership.** `/v1/files` stores files under the
  server's provider account and any valid key can use or delete any file id it knows.
- **Errors do not leak.** Every failure uses one envelope with a request id; a provider
  rejecting the server's credentials looks like any other 502 to the caller, and unexpected
  exceptions return a generic message.
- **Prompts are not logged.** The access log holds method, path, status, duration and a hashed
  caller id. Provider error messages are logged and may occasionally quote request content.
- **Secrets.** Keep `.env` out of version control and images (`.gitignore` and `.dockerignore`
  both exclude it). `prompt_path` on a module is read from disk as given: never set it from
  user input.

## Testing

```bash
python -m pytest                      # offline suite; safe to run anywhere
python -m pytest -m providers         # only provider tests
RUN_LIVE_TESTS=1 python -m pytest -m live    # calls paid APIs (PowerShell: $env:RUN_LIVE_TESTS=1 first)
```

The default run is offline: SDK calls are mocked, retry delays are patched to zero, and files
named `tests/test_live_*.py` are skipped unless `RUN_LIVE_TESTS=1`, so a plain `pytest` can
never spend money. CI (`.github/workflows/ci.yml`) runs the offline suite on Python 3.11 and
3.12 with placeholder credentials, enforces the 200-line limit, and audits dependencies with
`pip-audit`. See [`tests/README.md`](tests/README.md) for markers and the live suites.

## Docker

```bash
docker build -t llm-api .
docker run --rm -p 8000:8000 --env-file .env llm-api
```

The image is based on `python:3.12-slim`, runs as an unprivileged user, serves
`uvicorn api.main:app` on port 8000 with a single process, and has a health check on `/health`.
Secrets are supplied at run time and are never baked in (`.dockerignore` excludes `.env`). Because
`.env.example` sets `ENVIRONMENT=development`, set `ENVIRONMENT=production`, `API_KEYS` and
`ALLOWED_MODELS` for any real deployment. Put a TLS-terminating proxy in front, and set
`TRUST_PROXY_HEADERS` and `ALLOWED_HOSTS` to match it.

## Project layout

```
api/                  FastAPI service (see api/README.md)
core/
  llm_models/         The LLM engine
    schemas/          Message, MediaPart, ToolCall, GenerationRequest, LLMResponse, StreamEvent, ...
    providers/        gemini, openai, anthropic, ollama, vllm, perplexity, openai_compat
    utils/            Local media decoding and adaptation
    router.py         ModelRouter and the module-level helpers
    base_provider.py  LLMProvider, the contract every provider implements
    registry.py       Provider key -> class (lazy imports)
    model_names.py    The provider/model naming convention
    errors.py         LLMError hierarchy
    retry.py, request_resolver.py, attachments.py, structured.py, streaming.py,
    tool_loop.py, reasoning.py, usage.py, client_cache.py, capabilities.py,
    provider_features.py, judge.py, module_loader.py, cost_tracker.py, cost_summary.py
  modules/            Prompt modules (Base and examples)
  prompts/            Prompt text files
  scripts/            Runnable harnesses (they call real APIs)
utils/                Infrastructure with no LLM knowledge: env, io, logging, db, concurrency, document, s3
assets/               model_pricing.csv
tests/                Offline suite and live suites
.github/workflows/    CI
Dockerfile, .dockerignore, requirements.txt, pytest.ini, .env.example
GEMINI.md             Guide for coding agents working in this repository
```

Per-directory detail: [`core/README.md`](core/README.md),
[`core/llm_models/README.md`](core/llm_models/README.md),
[`core/llm_models/providers/README.md`](core/llm_models/providers/README.md),
[`core/modules/README.md`](core/modules/README.md), [`utils/README.md`](utils/README.md),
[`utils/db/README.md`](utils/db/README.md), [`api/README.md`](api/README.md),
[`tests/README.md`](tests/README.md).

## Architectural rules

1. **Every Python file is under 200 lines.** Large modules are split into packages. CI enforces it.
2. **Absolute imports only.** `from utils.logging import get_logger`, never `from .x import y`.
3. **Providers do only what is provider-specific.** Request resolution, retries, tool execution,
   structured-output parsing, reasoning extraction and cost tracking live once in
   `LLMProvider`. A provider translates the neutral request to its SDK and the result back.
4. **Go through the router.** Application code calls `ModelRouter` (or the helpers in
   `router.py`) rather than constructing a provider. Model names belong in `core/modules/`.
5. **SDKs are imported lazily**, so using one provider needs neither the other SDKs nor their keys.
6. **One retry layer.** SDK clients are created with their own retries off; `core.llm_models.retry`
   is the only place requests are retried.

## Upgrading and behaviour changes

If you have code or prompt modules from before the provider-neutral refactor:

- **`Base` sampling defaults are now `None`.** `temperature`, `top_p`, `top_k`,
  `presence_penalty`, `frequency_penalty` and `logprobs` used to default to values such as
  0.2, 0.8 and 40. A field left at `None` is not sent and the provider's own default applies,
  because several current models reject sampling parameters. Set them explicitly where you
  depend on them.
- **`response_mime_type` now defaults to `None`** instead of `"application/json"`. Calls no
  longer ask for JSON unless you set `structure` or `response_mime_type="application/json"`.
- **Some providers drop parameters they cannot honour.** Anthropic never sends sampling
  parameters, and OpenAI reasoning models have them stripped. They are ignored silently.
- **Ollama no longer pulls missing models automatically.** Set `OLLAMA_AUTO_PULL=true` (also `1`
  or `yes`) to restore it, or call `OllamaProvider.pull_model()`. Without it a missing model
  fails with a message pointing at the setting. `core/scripts/test_ollama.py` includes a
  download test that needs it.
- **`max_retries` means total attempts** (default 3), and it is the only retry layer.
- **`model_response` can return an `LLMResponse`** when the model answers with tool calls and no
  text. Use `generate()` if you want a consistent type.
- **`upload_media` returns a `MediaPart`** by default. Older shapes are still accepted as
  `uploaded_file`.
- **Writing a provider is different.** Implement `_generate`, `_stream` and `translate_error`
  and declare `capabilities`; the old per-provider `media_handler.py` / `response_handler.py`
  layout is gone (see the providers README).

## Not covered

The core covers chat generation and the common adjacent endpoints listed above. These are not
wrapped, though each is still reachable through the SDK client on the provider
(`router.provider_for(module).client`):

- OpenAI: Realtime API, Batch API, fine-tuning, vector stores and file search management,
  video generation.
- Anthropic: Message Batches, Managed Agents.
- Gemini: Live API, Veo video generation.
- Provider-specific beta features not reachable through `provider_options`.
- Server-side tool execution in the HTTP API (by design: tools run on the client).
- Authentication beyond static API keys, per-key quotas and a shared rate limiter.
