# Project Overview

This repository is a modular, scalable Python template designed for building robust applications that integrate with Large Language Models (LLMs) such as Google Gemini, OpenAI, Anthropic, Ollama, vLLM, and Perplexity. It abstracts away provider-specific implementations behind one provider-neutral data model (messages, tools, requests, responses, stream events, errors), offering unified interfaces for prompt configuration, model routing with fallbacks, streaming, structured output, tool calling, media attachments (PDF, image, audio, video), cost calculation, parallel execution, and complex file conversions. A FastAPI service in `api/` exposes the same core over HTTP.

## Core Architectural Principles
1. **File Readability & Maintainability:** No Python file in the codebase exceeds **200 lines** (CI enforces this across the whole repository, tests included). Large modules are split into logical subpackages.
2. **Absolute Imports:** All internal module imports use absolute import paths (e.g. `from utils.logging import get_logger`, `from core.llm_models.registry import get_provider_class`). Relative imports (`from .` or `from ..`) are strictly forbidden.
3. **One Provider Contract:** Every provider subclasses `LLMProvider` and implements only `_generate`, `_stream` and `translate_error`, plus a `capabilities` set. Everything provider-independent (request resolution, retries, tool loop, structured-output parsing, reasoning extraction, usage and cost recording) lives once in `core/llm_models/base_provider.py` and the modules it calls. Provider subpackages need only `__init__.py` and `provider.py`; the other files differ per provider (request builders, response and stream handlers, error translation, ...).
4. **Single Retry Layer:** SDK clients are created with their own retries disabled; `core/llm_models/retry.py` is the only place a request is retried.
5. **Lazy SDK Imports:** Provider classes and SDKs are imported on first use, so using one provider needs neither the other SDKs nor their credentials.

---

### `assets/model_pricing.csv`
This file is the central source of truth for the pricing of the models the framework knows. It acts as a local database containing metadata for dozens of models across different providers.
*   **Structure:** It maps `model_id` (e.g., `gpt-4o`, `gemini-2.5-pro`) and details costs per million tokens for input, output, cached context, and tiered high-context pricing (e.g., input > 200k). An `api_type` column (`chat_completions`, `responses` or `N/A`) tells the OpenAI provider which API serves a model. Rows are keyed by the **bare** model id, without the `provider/` prefix used in module configs, and are matched exactly.
*   **Not required for routing:** A model absent from this file still runs; it is simply reported at `$0.00` with a warning. Add a row when you want its cost tracked.
*   **Dependency in `core/llm_models/cost_tracker.py`:** The singleton tracking class uses this CSV to resolve transaction costs in real time. Per-call history is kept in a bounded deque (`COST_HISTORY_LIMIT`, default 10000); totals are unaffected by trimming.

---

## 1. Core Module (`core/`)

The `core/` directory contains the foundational logic for interacting with AI models, defining prompts, and routing requests across LLM providers.

### `core/modules/base.py`
Defines the `Base` class, which extends Pydantic's `BaseModel`. This is the standard configuration schema for defining LLM prompts and their runtime parameters. **A field left at `None` is not sent, so the provider's own default applies.**
*   **Key Attributes:**
    *   `prompt` (str | None), `system_prompt` (str | None): The instruction text.
    *   `messages` (list[Message] | None): Conversation history sent before `prompt`.
    *   `structure` (Any): Optional Pydantic model class (validated result), JSON-schema dict, or other truthy value meaning JSON output.
    *   `model` (str | None): Primary model in the canonical `provider/model` form (e.g., `"gemini/gemini-2.5-pro"`). No default.
    *   `models` (list[str]): Defaults to three Gemini models. The chain is `model` followed by `models`; if only `models` is given, its first entry is primary. Not de-duplicated. Set `models=[]` for no fallbacks.
    *   `temperature`, `top_p`, `top_k`, `max_tokens`, `presence_penalty`, `frequency_penalty`, `seed`, `stop_sequences`, `logit_bias`, `logprobs`, `top_logprobs`: all default to `None` (not sent). Several current models reject sampling parameters.
    *   `reasoning_budget` (int | "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max" | None), `return_reasoning` (bool).
    *   `response_mime_type` (str | None): defaults to `None` (it used to be `"application/json"`).
    *   `stream` (bool), `candidate_count`, `service_tier`, `safety_settings`, `user`, `metadata`.
    *   `tools`, `tool_choice`, `parallel_tool_calls`, `max_tool_rounds` (default 8): see Tools below.
    *   `cache_prompt` (bool | "5m" | "1h"), `cache_key`, `cached_content`: prompt caching.
    *   `return_citations`, `search_domain_filter`, `search_recency_filter`: search and retrieval (Perplexity, grounding).
    *   `timeout`, `max_retries` (total attempts, default 3).
    *   `provider_options` (dict): provider-specific arguments merged into the SDK call as-is.
*   **Tools:** `tools` entries may be a `ToolDefinition`, a Python function (declared from its signature and docstring and executed automatically by the tool loop), a Pydantic model class (declared from its schema), or anything else, which is passed through to the provider as a native tool.
*   **Use Case / REQUIREMENT:** When a new module is to be created, the new module **must** inherit from this `Base` class and set its target variables prior to interacting with the model pipeline.

### `core/llm_models/schemas/`
The provider-neutral data model: `Message` (`role`, `content`, `provider_content` for verbatim replay), `TextPart`, `MediaPart` (exactly one of inline `data`, `url`, `file_id`, `native`), `ToolCall`, `ToolResult`, `ToolDefinition`, `ToolChoice`, `ToolSet`, `GenerationRequest` (the fully resolved call, a dataclass), `LLMResponse`, `StreamEvent`, `Usage`, `Citation`, `ModelInfo`, `FileReference`, `Transcription`. Providers translate to and from these; nothing outside a provider package should touch SDK types.

### `core/llm_models/base_provider.py`
Contains the abstract base class `LLMProvider` that all provider-specific implementations inherit from (together with the `OptionalFeatures` mixin in `provider_features.py`).
*   **Abstract Methods (must be implemented by every provider):**
    *   `_generate(request: GenerationRequest) -> LLMResponse`: one non-streaming call. Raise SDK errors as-is.
    *   `_stream(request: GenerationRequest) -> Iterator[StreamEvent]`: yield events ending in a `done` event (use `StreamAccumulator` from `streaming.py`).
    *   `translate_error(error) -> LLMError`: map SDK exceptions onto the shared hierarchy in `errors.py`.
*   **Class attributes:** `name` and `capabilities` (a frozenset of `Capability` values from `capabilities.py`).
*   **Provided by the base class:** `generate()`, `stream()`, `model_response()`, `build_request()`, `upload_media()` (default: inline `MediaPart`), `embed_content()` and `evaluate_response()`. `model_response()` returns the parsed object or text, `[value, reasoning]` with `return_reasoning`, a generator when streaming, or the full `LLMResponse` when the model answered only with tool calls.
*   **Optional features** (raise `UnsupportedFeatureError` unless a provider overrides them): `_count_tokens`, `list_models`, `upload_file`, `delete_file`, `generate_image`, `synthesize_speech`, `transcribe`.
*   **Supporting modules:** `request_resolver.py` (kwargs > module > provider's own module precedence, builds `GenerationRequest`), `retry.py` (backoff, `Retry-After`), `tool_loop.py`, `structured.py`, `reasoning.py` (`<think>` tag splitting), `streaming.py`, `attachments.py` (normalises `uploaded_file`), `utils/media_adapt.py` (local PDF-to-text and video-to-frames), `client_cache.py` (process-wide SDK clients keyed by a hash of the config), `usage.py` (usage to cost tracker), `judge.py` (`JudgeResult`), `module_loader.py` (`prepare_module`, loads `prompt_path`).

### `core/llm_models/errors.py`
`LLMError` (with `retryable`, `status_code`, `retry_after`, `provider`) and subclasses: `InvalidRequestError`, `AuthenticationError`, `PermissionDeniedError`, `ModelNotFoundError`, `RequestTooLargeError`, `ContentFilterError`, `RateLimitError`, `ProviderTimeoutError`, `ProviderUnavailableError`, `EmptyResponseError`, `StructuredOutputError`, `UnsupportedFeatureError`, `AllModelsFailedError`. The rate limit, timeout, unavailable, empty-response and structured-output errors are retryable.

### `core/llm_models/cost_tracker.py` & `cost_summary.py`
Singleton class defining the `CostTracker` and table reporting utility `cost_summary.py`.
*   *Flow:* After each successful call `usage.record_usage` computes the cost (cache writes are billed as input, cache reads at the cached rate) and records it via `record_transaction`. Failed primary/fallback attempts are recorded via `record_failed_attempt` as zero-token, zero-cost rows with `status="failed"`.
*   **`print_final_summary()`:** Hooked to `atexit`; prints a table of every recorded transaction (failed models labeled `model (failed)`) at exit.

### `core/llm_models/router.py`
The unified entry point (`ModelRouter`, and module-level helpers sharing one instance). **IMPORTANT: When calling an LLM, you must default to using `ModelRouter`. Direct instantiation of provider-specific files should be avoided.**
*   **Methods:** `generate()` (full `LLMResponse`), `stream()` (normalised `StreamEvent`s), `model_response()` / `router_response()` (the original convenience call), `upload_media()`, `embed_content()`, `count_tokens()`, `evaluate_response()`, `provider_for()` (the primary model's provider, for capability-specific calls such as `list_models` or `upload_file`).
*   **Provider selection:** The provider is read off the canonical `provider/model` prefix (`gemini`/`google`, `openai`, `anthropic`/`claude`, `perplexity`/`sonar`, `ollama`, `vllm`; see `model_names.py`). A bare name is inferred from a well-known prefix with a warning. Providers are built lazily through `registry.get_provider_class`.
*   **Fallback chain:** `generate`, `stream` and `model_response` walk the chain across providers. Each failed model is recorded as a zero-token `(failed)` row. A single-model chain raises the provider's own error; a longer one raises `AllModelsFailedError`. For streams, fallback applies only until the first event.

### `core/llm_models/registry.py` and `model_names.py`
`registry._PROVIDER_PATHS` maps a canonical provider key (`google`, `openai`, `anthropic`, `ollama`, `vllm`, `perplexity`) to `"module.path:ClassName"`; `register_provider()` adds one. `model_names.PROVIDER_ALIASES` maps accepted model-name prefixes onto those keys.

### `core/llm_models/providers/`
One subpackage per provider, plus `openai_compat/`, the Chat Completions implementation shared by OpenAI, vLLM and Perplexity (a `ChatDialect` captures how each server differs). Each provider's capability set is declared in its `provider.py`.
*   **`gemini/` (`GeminiProvider`, key `google`)**: `google-genai`. Developer API key or Vertex AI service account via `GEMINI_KEY_TYPE`. Chat, streaming, structured output, tools and native tools, thinking, implicit and explicit caching (`create_cache`), embeddings, token counting, Files API (API-key mode only), image generation (Imagen or native image models), speech and transcription.
*   **`openai/` (`OpenAIProvider`)**: Chat Completions and the Responses API, chosen per model by `model_rules.py` (`provider_options["api"]` overrides). Embeddings, Files, image generation, speech, transcription, token counting.
*   **`anthropic/` (`AnthropicProvider`)**: Messages API (`anthropic` 2.x). Never sends sampling parameters; `model_traits.py` holds the per-model rules (thinking style, effort levels, forced tool calls). Token counting, Models API, Files API, prompt caching, citations.
*   **`ollama/` (`OllamaProvider`)**: Local or cloud Ollama (`OLLAMA_URL`, `OLLAMA_KEY`). Inline media only. Does not pull missing models unless `OLLAMA_AUTO_PULL` is truthy (`1`, `true`, `yes`).
*   **`vllm/` (`VLLMProvider`)**: A self-hosted OpenAI-compatible server (`VLLM_URL`, default `http://localhost:8000/v1`). Adds `rerank()` and `score()`; tokenizer-based token counting.
*   **`perplexity/` (`PerplexityProvider`)**: Sonar models over the OpenAI-compatible endpoint; citations; no tools.

### `core/llm_models/utils/`
`media_utils.py` decodes media locally (`extract_text_from_pdf_bytes`, `process_video_frames`, `encode_image_base64`). `media_adapt.py` uses it to convert a media part a provider cannot take natively (PDF or text to text, video to frames) or to reject it with `UnsupportedFeatureError`.

### How to add a new provider
1. Create `core/llm_models/providers/<name>/` with `__init__.py` (re-export the class) and `provider.py`.
2. Subclass `LLMProvider`. Set `name` and `capabilities` (only what the API really supports). Implement `_generate`, `_stream` and `translate_error`. Build the SDK client through `client_cache.get_client` with SDK retries off, and import the SDK lazily.
3. Translate `GenerationRequest` into SDK arguments in a request builder (send a field only when it is set, merge `request.options` last), and results back into `LLMResponse`/`StreamEvent` (use `StreamAccumulator`). Use `utils/media_adapt.adapt_parts` for media. Do not add retry, tool-loop, parsing or cost code.
4. Override only the optional features the API has (`embed_content`, `_count_tokens`, `list_models`, `upload_file`, ...).
5. Register it: add the key to `_PROVIDER_PATHS` in `registry.py` and the prefix aliases to `PROVIDER_ALIASES` in `model_names.py`, and add the class to `providers/__init__.py`.
6. Add credentials to `.env.example` (and `ROUTED_SECRET_NAMES` in `utils/env/constants.py` if they must follow `KEY_LOCATION`), pricing rows to `assets/model_pricing.csv`, and an offline test file (see `tests/conftest.py` for `ScriptedProvider`).
7. Keep every file under 200 lines and every import absolute.

---

## 2. HTTP API (`api/`)

A FastAPI app (`api.main:create_app`, served with `uvicorn api.main:app`). It calls the core only through `api/services/llm.py`. Endpoints: `/health`, `/ready`, `/v1/providers`, `/v1/models`, `/v1/chat` (JSON or SSE), `/v1/chat/upload`, `/v1/tokens/count`, `/v1/embeddings`, `/v1/images/generations`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/files`. See `api/README.md`.
*   **Settings** (`api/config.py`) fail closed: unset `ENVIRONMENT` is production, no `API_KEYS` stops startup, an empty `ALLOWED_MODELS` denies all models outside development, and the client escape hatches (`ALLOW_PROVIDER_OPTIONS`, `ALLOW_NATIVE_TOOLS`, `ALLOW_REMOTE_MEDIA_URLS`) are off.
*   **Security layers:** API-key auth (constant-time), in-memory per-process rate limiting, body-size and upload limits, public-https-only URL rule, a denylist for `provider_options` keys, security headers, one error envelope that never leaks provider credential failures, access logs without bodies.
*   Tools are never executed server-side. Server-owned settings (timeout, retries, fallback chain) are set in `services/module_factory.py`, never by the client.

---

## 3. Utilities Module (`utils/`)

Helper scripts for infrastructure, conversion, and system-level operations divided into domain subpackages:

### `utils/env/` (`env_ops.py`, `constants.py`, `aws_secrets.py`, `gemini_credentials.py`)
A hybrid local/cloud secrets manager mapping local overrides contextually scaling complex cloud infrastructures robustly via `boto3`.
*   **`KEY_LOCATION` switch:** `get_secret()` is the single entry point providers call for credentials. `LOCAL` resolves through `.env`; `AWS_SM` resolves against AWS Secrets Manager bundle named by `SECRET_NAME`. Names listed in `ROUTED_SECRET_NAMES` follow the switch; everything else is read from `.env`.

### `utils/io/` (`file_ops.py`)
Standardized I/O operations (`read_file`, `get_file`, `read_prompt`, `read_csv`) ensuring utf-8 encodings and proper error handling.

### `utils/logging/` (`logger.py`, `lambda_logger.py`)
Provides a dual-output logging system driven by `LOGGING_MODE` (`NORMAL` vs `LAMBDA`) and `LOGGING_LEVEL`.

### `utils/db/` (`base.py`, `helpers.py`, `router.py`, `sqlite/`, `postgres/`, `mysql/`)
Interoperable database connectors and factory router supporting SQLite, PostgreSQL, and MySQL.

### `utils/document/` (`markitdown.py`)
Microsoft `MarkItDown` integration converting documents, URLs, and media into Markdown.

### `utils/concurrency/` (`parallel_executor.py`)
Multi-threading execution utility with rate limiting and thread safety.

---

## 4. Testing and Usage

*   `pytest` runs the **offline** suite (SDK calls are mocked; retry delays are patched out). Files named `tests/test_live_*.py` call paid APIs and are skipped unless `RUN_LIVE_TESTS=1` (`tests/conftest.py`). `tests/conftest.py` also provides `ScriptedProvider`, a provider that replays scripted results. Markers are declared in `pytest.ini`. Do not run live tests or the scripts below unless asked: they spend money.
*   `tests/run_parallel_openai_tests.py` and `tests/run_parallel_gemini_tests.py` call the live test functions directly, so the `RUN_LIVE_TESTS` gate does not apply to them.
*   `core/modules/test_module.py`: Example prompt module derivation (`FileSummaryPrompt`).
*   `core/scripts/test_script.py`: Parallel throughput harness (1000 real calls by default). `core/scripts/test_ollama.py`: Ollama checks against a local server.
*   CI (`.github/workflows/ci.yml`): offline tests on Python 3.11 and 3.12, the 200-line check, and `pip-audit`.
*   `Dockerfile`/`.dockerignore`: a non-root image serving `uvicorn api.main:app` on port 8000.
