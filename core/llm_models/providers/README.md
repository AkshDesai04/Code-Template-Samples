# `core/llm_models/providers/`

One subpackage per supported backend (`gemini`, `openai`, `anthropic`, `ollama`, `vllm`,
`perplexity`), plus `openai_compat/`, the Chat Completions implementation shared by OpenAI,
vLLM and Perplexity.

**Note:** Do not import provider classes directly in application code. `ModelRouter` builds
them from `provider/model` names through `core/llm_models/registry.py`, which imports each
class lazily so that one provider never requires another's SDK or credentials. The package
`__init__.py` also resolves the six class names lazily (`from core.llm_models.providers import
GeminiProvider`).

## Providers

| Subpackage | Class | Registry key | SDK | Credentials |
|---|---|---|---|---|
| `gemini/` | `GeminiProvider` | `google` | `google-genai` | `GEMINI_KEY_TYPE`, `GEMINI_KEY` or a service account |
| `openai/` | `OpenAIProvider` | `openai` | `openai` | `OPEN_AI_KEY`, optional `OPENAI_BASE_URL`, `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID` |
| `anthropic/` | `AnthropicProvider` | `anthropic` | `anthropic` 2.x | `ANTHROPIC_KEY` |
| `ollama/` | `OllamaProvider` | `ollama` | `ollama` | `OLLAMA_URL`, optional `OLLAMA_KEY`, `OLLAMA_AUTO_PULL` |
| `vllm/` | `VLLMProvider` | `vllm` | `openai` (base URL) | `VLLM_URL`, optional `VLLM_KEY` |
| `perplexity/` | `PerplexityProvider` | `perplexity` | `openai` (base URL) | `PERPLEXITY_KEY` |

Credentials are read with `utils.env.get_secret`, so they follow `KEY_LOCATION`.

Model-name prefixes that route to each key (`model_names.PROVIDER_ALIASES`): `gemini` and
`google`; `openai`; `anthropic` and `claude`; `ollama`; `vllm`; `perplexity` and `sonar`.

## Layout of each package

Only `__init__.py` (re-exports the class) and `provider.py` are required. The rest differs by
what the API needs.

| Package | Files |
|---|---|
| `gemini/` | `provider.py`; `client.py` (API key or Vertex client); `request_builder.py`, `contents.py` (messages to `contents`), `parts.py`; `response_handler.py`, `stream_handler.py`, `citations.py`; `media_handler.py` (parts, Files API), `media_generation.py` (images, speech, transcription); `embeddings.py`; `caching.py` (explicit cache, token counting); `error_translation.py` |
| `openai/` | `provider.py`; `model_rules.py` (which API serves a model, parameters a model rejects); `client.py`, `errors.py`; `chat.py` (Chat Completions via `openai_compat`); `responses_api.py`, `responses_builder.py`, `responses_input.py`, `responses_handler.py`, `responses_stream.py` (Responses API); `structured_formats.py`; `resources.py` (model list, Files); `media_api.py` (images, speech, transcription) |
| `anthropic/` | `provider.py`; `model_traits.py` (per-model rules); `request_builder.py`, `message_builder.py`, `thinking.py`; `response_handler.py`, `stream_handler.py`; `media_handler.py`; `resources.py` (token counting, models, Files); `error_translation.py` |
| `ollama/` | `provider.py`; `config.py`; `request_builder.py`, `message_builder.py`, `media_handler.py`; `response_handler.py`; `models.py` (pulling, listing, embeddings); `error_map.py` |
| `vllm/` | `provider.py`; `config.py`; `request_builder.py` (a `ChatDialect`, thinking toggle); `server_api.py` (tokenize, score, rerank, discovery) |
| `perplexity/` | `provider.py`; `request_builder.py` (a `ChatDialect`) |
| `openai_compat/` | `client.py` (client, error translation, embeddings); `dialect.py` (`ChatDialect`); `messages.py`; `request_builder.py`; `response_handler.py` (completions and stream chunks) |

## The contract

Every provider subclasses `LLMProvider` (`core/llm_models/base_provider.py`), whose constructor
is `__init__(api_key: Optional[str], base_config: Base)` (the router passes `None` for the key;
a provider resolves its own).

A provider **must** implement:

```python
def _generate(self, request: GenerationRequest) -> LLMResponse: ...
def _stream(self, request: GenerationRequest) -> Iterator[StreamEvent]: ...   # ends with a "done" event
def translate_error(self, error: Exception) -> LLMError: ...
```

and declare two class attributes:

```python
name = "myprovider"
capabilities = frozenset({Capability.CHAT, Capability.STREAMING, ...})
```

A provider **may** override the optional features it supports, each of which raises
`UnsupportedFeatureError` by default (`provider_features.py`): `embed_content`, `_count_tokens`
(called by `count_tokens`), `list_models`, `upload_file`, `delete_file`, `generate_image`,
`synthesize_speech`, `transcribe`, and `upload_media` (default: an inline `MediaPart`).

The base class then provides, identically for every provider:

| Provided | Where |
|---|---|
| `generate()`, `stream()`, `model_response()`, `evaluate_response()` | `base_provider.py` |
| Request resolution (kwargs > module > provider's module; alias kwargs; `provider_options` merged into `request.options`) | `request_resolver.py` |
| Retries with backoff for errors where `LLMError.retryable` is true | `retry.py` |
| Python-callable tool execution loop | `tool_loop.py` |
| Structured-output parsing and validation | `structured.py` |
| `<think>` tag splitting and `return_reasoning` | `reasoning.py` |
| Empty-response and blocked-response errors, `Usage` to cost | `base_provider.py`, `usage.py` |
| Stream assembly (`StreamAccumulator`) | `streaming.py` |

### What a provider is responsible for

- **Send a field only when the request sets it.** `None` means "provider default"; never invent
  defaults. Leave out, or strip, parameters the model rejects, and say so in a comment.
- **Merge `request.options` last**, so `provider_options` can reach any SDK argument the neutral
  request does not model.
- **Create the SDK client through `client_cache.get_client`** with the SDK's own retries
  switched off and the SDK imported lazily.
- **Raise SDK errors as they are** from `_generate`/`_stream`; `translate_error` classifies them
  (use `errors.error_from_status` for HTTP-shaped errors). Never raise a message containing a
  credential.
- **Report `Usage` normalised**: `input_tokens` excludes cached tokens, which go in
  `cached_tokens` (cache writes in `cache_write_tokens`).
- **Keep `Message.provider_content`.** Store the provider's own assistant content there and
  replay it when the same provider sees the message again (thinking signatures, reasoning
  items). Other providers ignore it.
- **Handle media with `utils/media_adapt.adapt_parts`**, declaring which kinds the API accepts
  natively, so everything else is converted locally or rejected before a request is sent.

### Reasoning

`return_reasoning` works on every provider; the `reasoning` setting (an effort name or a token
budget) is translated to whatever each API takes. Where thoughts come from: Gemini thought
parts, Anthropic thinking blocks, OpenAI Responses reasoning summaries, vLLM
`reasoning_content`, and `<think>` tags inline in the text (vLLM, Perplexity's reasoning
models, Ollama models that write them). `reasoning` is `None` when the model produced none.

## Capabilities

The `capabilities` sets, as declared in each `provider.py`. They describe the provider's API,
not every model behind it.

| Capability | gemini | openai | anthropic | ollama | vllm | perplexity |
|---|---|---|---|---|---|---|
| `chat`, `streaming`, `structured_output` | yes | yes | yes | yes | yes | yes |
| `tools` | yes | yes | yes | yes | yes | - |
| `native_tools` | yes | yes | yes | yes | - | - |
| `reasoning` | yes | yes | yes | yes | yes | yes |
| `prompt_caching` | yes | yes | yes | - | - | - |
| `logprobs` | yes | yes | - | yes | yes | - |
| `citations` | yes | yes | yes | - | - | yes |
| `vision` | yes | yes | yes | yes | yes | yes |
| `document_input` | yes | yes | yes | yes | yes | yes |
| `audio_input` | yes | yes | - | - | yes | - |
| `video_input` | yes | yes | - | yes | yes | - |
| `embeddings` | yes | yes | - | yes | yes | - |
| `token_counting` | yes | yes | yes | - | yes | - |
| `model_listing` | yes | yes | yes | yes | yes | - |
| `files` | yes (API key only) | yes | yes | - | - | - |
| `image_generation`, `speech` | yes | yes | - | - | - | - |
| `transcription` | yes | yes | - | - | yes | - |

Document support on ollama, vllm and perplexity (and OpenAI/Ollama video) works by local
conversion: PDF and text-like files become text, video becomes sampled frames.

## Provider notes

- **Gemini.** `GEMINI_KEY_TYPE=GEMINI_KEY` uses the Developer API; `SERVICE_ACC_JSON` uses Vertex
  AI (project and location from `GEMINI_PROJECT` / `GEMINI_LOCATION`, then Google's own
  variables, then the service-account file). Files API only with an API key. Extras:
  `create_cache()` / `delete_cache()` for explicit context caching. `candidate_count` above 1
  is accepted but only the first candidate becomes the response.
- **OpenAI.** `select_api` picks Responses or Chat Completions per request: a forced
  `provider_options["api"]`, then native tools (Responses only), then the pricing CSV's
  `api_type` column, then model-family markers. Reasoning models (`o1`, `o3`, `o4`, `gpt-5`
  except `-chat`) lose `temperature`, `top_p`, the penalties, `logit_bias` and logprobs; a
  non-reasoning model loses `reasoning`. Values passed in `provider_options` are never removed.
  A numeric reasoning budget has no OpenAI equivalent and is ignored.
- **Anthropic.** `temperature`, `top_p`, `top_k`, `seed`, penalties, `logit_bias`, logprobs,
  `cached_content` and `cache_key` are not sent (the API version in use rejects the sampling
  ones). `max_tokens` defaults to 16,000, or 64,000 when streaming. `cache_prompt` adds
  `cache_control` (`True` or a TTL string). `provider_options` is merged into the request
  (`betas`, `container`, `mcp_servers`, ...); with `betas` the call goes through
  `client.beta.messages`. JSON-schema keywords structured outputs rejects (`minimum`,
  `maxLength`, ...) are dropped from the schema; the result is still validated against the
  Pydantic class. Video is converted to frames locally even though `video_input` is not
  declared.
- **Ollama.** Host from `OLLAMA_URL` (default `http://localhost:11434`); `OLLAMA_KEY` is sent as
  a bearer token. **Media must be inline**: remote URLs and file ids are refused so the server
  never fetches arbitrary URLs. Missing models are **not** pulled unless `OLLAMA_AUTO_PULL` is
  `1`, `true` or `yes` (the 404 error says so). Extras: `running_models()`, `pull_model(name)`.
  Model options such as `num_ctx` go in `provider_options`.
- **vLLM.** The server decides what works: tools need `--enable-auto-tool-choice` and a
  `--tool-call-parser`. `reasoning="none"` (or `0`) sets `chat_template_kwargs.enable_thinking`
  false, anything else true. Guided decoding (`guided_regex`, `guided_choice`,
  `structured_outputs`, ...) and sampling extras (`min_p`, `repetition_penalty`, ...) go in
  `provider_options` and land in `extra_body`. Extras: `rerank()`, `score()`. Token counting uses
  the server's `/tokenize` route.
- **Perplexity.** No tools. `reasoning` is only sent to the deep-research model.
  `response_format` of type `json_object` is dropped; JSON schemas are still sent. Search
  controls beyond `search_domain_filter` and `search_recency_filter` (`search_mode`,
  `web_search_options`, ...) go in `provider_options`. Citations are on
  `LLMResponse.citations`.

## Adding a provider

1. Create `providers/<name>/__init__.py` (exports the class) and `provider.py`.
2. Subclass `LLMProvider`; set `name` and `capabilities`; implement `_generate`, `_stream`,
   `translate_error`. Keep request building, response parsing and error mapping in their own
   files so no file passes 200 lines.
3. Register the key in `registry.py` (`_PROVIDER_PATHS`) and the prefixes in `model_names.py`
   (`PROVIDER_ALIASES`); add the class to `providers/__init__.py`.
4. Add credentials to `.env.example`, pricing rows to `assets/model_pricing.csv`, and offline
   tests that mock the SDK (`tests/conftest.py` has a `ScriptedProvider` for base-class behaviour).

An OpenAI-compatible server needs far less: build a `ChatDialect` and reuse `openai_compat`
the way `vllm/` and `perplexity/` do.
