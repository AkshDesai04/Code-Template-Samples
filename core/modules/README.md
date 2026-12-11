# `core/modules/`

Prompt configuration. A "module" is a Pydantic model that bundles a prompt with every
setting the call needs (model, fallbacks, sampling, output schema, tools) into one object you
hand to `ModelRouter`.

This is the **only** place model names and fallback lists should be written. Providers
never hardcode them.

## Contents

- **`base.py`**: the `Base` class every module inherits from.
- **`test_module.py`**: `FileSummaryPrompt`, a worked example.
- **`__init__.py`**: empty.

## Usage

```python
from core.modules.base import Base
from core.llm_models.router import model_response, generate


class SummarisePrompt(Base):
    prompt: str = "Summarise the following document."
    model: str = "gemini/gemini-2.5-flash"
    models: list[str] = ["openai/gpt-4o-mini"]
    temperature: float = 0.0          # opt in: unset fields are not sent


text = model_response(SummarisePrompt())        # str (or a parsed object if `structure` is set)
response = generate(SummarisePrompt())         # LLMResponse: text, usage, tool_calls, ...
```

The router extracts the model fallback chain and per-call settings from the module instance.
Keyword arguments to a router call override the module for that call.

## Model naming

`model` and every entry in `models` must use the canonical `provider/model`
form:

```python
model: str = "anthropic/claude-sonnet-4-6"
models: list[str] = ["gemini/gemini-2.5-pro", "openai/gpt-4o-mini"]
```

Valid prefixes are defined by `PROVIDER_ALIASES` in `core/llm_models/model_names.py`:
`gemini`/`google`, `openai`, `anthropic`/`claude`, `perplexity`/`sonar`, `ollama`,
`vllm`. Everything after the first `/` is the model id, so
`vllm/meta-llama/Llama-3.1-8B` works.

A bare name still works but logs a warning on every call, and only resolves if the model
family is one the fallback heuristic recognises. Prefixing also means **a model that does
not exist yet routes correctly**, with no change to the router and no pricing row.

Fallbacks may cross providers freely: the router builds a fresh provider per attempt. The chain
is `model` followed by `models`, with no de-duplication; the default `models` list is three
Gemini models, so set `models=[]` when you want no fallback.

## `base.py`: the `Base` schema

A plain `pydantic.BaseModel` with no validators, so values are not checked beyond their type
hints. **A field left at `None` is not sent and the provider's own default applies.** In
particular the sampling fields and `response_mime_type` default to `None`: several current
models reject sampling parameters, and a call no longer asks for JSON unless you say so.

### Core

| Field | Type | Default |
|---|---|---|
| `prompt` | `str \| None` | `None` |
| `system_prompt` | `str \| None` | `None` |
| `messages` | `list[Message] \| None` | `None`. History sent before `prompt`; `system` turns are merged into the system prompt. |
| `structure` | `Any \| None` | `None`. A Pydantic class, a JSON-schema dict, or another truthy value for plain JSON. |

At least one of `prompt` and `messages` (or an attachment) is needed, or the call raises
`InvalidRequestError`.

### Model selection

| Field | Type | Default |
|---|---|---|
| `model` | `str \| None` | `None` |
| `models` | `list[str]` | `["gemini/gemini-2.5-pro", "gemini/gemini-2.5-flash", "gemini/gemini-2.5-flash-lite"]` |

### Generation

| Field | Type | Default |
|---|---|---|
| `temperature` | `float \| None` | `None` |
| `top_p` | `float \| None` | `None` |
| `top_k` | `int \| None` | `None` |
| `max_tokens` | `int \| None` | `None` |
| `reasoning_budget` | `int \| "none" \| "minimal" \| "low" \| "medium" \| "high" \| "xhigh" \| "max" \| None` | `None` |
| `return_reasoning` | `bool` | `False`. When `True`, `model_response` returns `[response, reasoning]`; `reasoning` is `None` when the model did not produce a chain of thought. |

### Penalties and sampling

| Field | Type | Default |
|---|---|---|
| `presence_penalty` | `float \| None` | `None` |
| `frequency_penalty` | `float \| None` | `None` |
| `seed` | `int \| None` | `None` |
| `stop_sequences` | `list[str] \| None` | `None` |
| `logit_bias` | `dict[str, float] \| None` | `None` |

### Response

| Field | Type | Default |
|---|---|---|
| `response_mime_type` | `str \| None` | `None`. Set `"application/json"` to ask for JSON without a schema. |
| `stream` | `bool` | `False` |

### Tools

| Field | Type | Default |
|---|---|---|
| `tools` | `Any \| None` | `None`. A list of `ToolDefinition`, Python functions, Pydantic model classes, or provider-native tools. |
| `tool_choice` | `Any \| None` | `None`. `"auto"`, `"none"`, `"required"`, a tool name, a `ToolChoice`, or a dict. |
| `parallel_tool_calls` | `bool \| None` | `None` |
| `max_tool_rounds` | `int` | `8`. Bound on the automatic tool loop. |

Python functions are declared from their signature and docstring and **executed automatically**
until the model answers. Anything else is left to the caller: the response has `tool_calls` and
`finish_reason == "tool_calls"`.

### Prompt caching

| Field | Type | Default |
|---|---|---|
| `cache_prompt` | `bool \| str` | `False`. `True` or a TTL such as `"5m"` / `"1h"` (Anthropic). |
| `cache_key` | `str \| None` | `None`. Routing hint for automatic caches (OpenAI `prompt_cache_key`). |
| `cached_content` | `str \| None` | `None`. Name of an explicit Gemini cache (`GeminiProvider.create_cache`). |

### Logging, provider features, search

| Field | Type | Default |
|---|---|---|
| `logprobs` | `bool \| None` | `None` |
| `top_logprobs` | `int \| None` | `None` |
| `service_tier` | `str \| None` | `None` |
| `candidate_count` | `int` | `1` |
| `safety_settings` | `Any \| None` | `None` |
| `user` | `str \| None` | `None` |
| `metadata` | `dict[str, str] \| None` | `None` |
| `return_citations` | `bool` | `True` |
| `search_domain_filter` | `list[str] \| None` | `None` |
| `search_recency_filter` | `str \| None` | `None` |

### Transport and escape hatch

| Field | Type | Default |
|---|---|---|
| `timeout` | `float \| None` | `None` |
| `max_retries` | `int` | `3`. The **total number of attempts**, not the number of retries. |
| `provider_options` | `dict[str, Any]` | `{}`. Provider-specific arguments merged into the SDK call last, as-is. |

`prompt_path` is not a `Base` field. A subclass may define it; when `prompt` is empty the
provider loads the prompt from that file. It is read as given, so never populate it from
user input.

### Portability

Not every field applies to every provider. The capability matrix is in the
[root README](../../README.md#provider-support); unsupported *parameters* are dropped silently
rather than erroring, while unsupported *features* raise `UnsupportedFeatureError`:

- Anthropic never sends `temperature`, `top_p`, `top_k`, `seed`, the penalties, `logit_bias`
  or logprobs.
- OpenAI reasoning models (`o1`/`o3`/`o4`/`gpt-5`) discard `temperature`, `top_p`, both
  penalties, `logit_bias` and logprobs.
- `search_*` and `return_citations` only do anything on Perplexity.
- `safety_settings` is Gemini-only. Gemini returns just the first candidate whatever
  `candidate_count` says.
- Perplexity declares no tools capability; do not rely on `tools` there.
- `stream=True` together with `structure` is not streamed by `model_response`: it returns the
  parsed object. Use `stream()` for events.
- `model_response(stream=True)` yields the provider's raw SDK chunks, or `[content_delta,
  reasoning_delta]` pairs with `return_reasoning`. `stream()` yields normalised `StreamEvent`s.
- `return_reasoning` is supported on every provider. How each surfaces the chain of thought is
  documented in `core/llm_models/providers/README.md`.

## `test_module.py`: `FileSummaryPrompt`

```python
class FileSummaryPrompt(Base):
    prompt: str = read_prompt("test_prompt")
    model: str = "openai/o3-mini-2025-01-31"
    stream: bool = False
```

Two things to notice:

1. `read_prompt('test_prompt')` runs at **class-definition time**, i.e. on import. A
   missing `core/prompts/test_prompt.txt` breaks the import, not the request.
2. It does not override `models`, so an OpenAI primary falls back to the
   inherited **Gemini** models. That cross-provider fallback is intentional and works,
   but it means a failure here needs `GEMINI_KEY` configured too.

## Conventions

- One class per logical task; name it after the job (`FileSummaryPrompt`,
  `InvoiceExtractPrompt`).
- Prefer `read_prompt('name')` over inline strings for anything longer than a line.
  See `core/prompts/README.md`.
- Set `structure` to a Pydantic class when you need parseable output. All six providers support
  structured output; schema details vary (see the provider notes).
- Do not set sampling fields unless you need them.
- Keep business logic out of these classes. They are configuration.
