# `core/llm_models/`

The LLM engine. A provider-neutral data model, the contract every provider implements, the
router that picks a provider and walks the fallback chain, and the shared machinery (retries,
tool execution, structured-output parsing, streaming, cost tracking) so that no provider has to
reimplement it.

## Contents

| Path | Purpose |
|---|---|
| `router.py` | `ModelRouter` and module-level helpers (`generate`, `stream`, `model_response`, `upload_media`, `embed_content`, `evaluate_response`). Picks a provider, walks the fallback chain. |
| `base_provider.py` | `LLMProvider`, the abstract base every provider subclasses. |
| `provider_features.py` | `OptionalFeatures` mixin: token counting, model listing, Files API, image/speech/transcription. Each raises `UnsupportedFeatureError` until a provider overrides it. |
| `capabilities.py` | The `Capability` enum a provider declares in its `capabilities` set. |
| `registry.py` | Provider key to class, imported lazily. `register_provider()` adds one. |
| `model_names.py` | The `provider/model` naming convention, aliases and bare-name inference. |
| `schemas/` | The neutral data model: `Message`, `TextPart`, `MediaPart`, `ToolCall`, `ToolResult`, `ToolDefinition`, `ToolChoice`, `GenerationRequest`, `LLMResponse`, `StreamEvent`, `Usage`, `Citation`, `ModelInfo`, `FileReference`, `Transcription`. Import from `core.llm_models.schemas`. |
| `errors.py` | The `LLMError` hierarchy and `error_from_status()`. |
| `request_resolver.py` | Builds a `GenerationRequest` from a module plus call-time overrides (precedence: explicit kwargs, then the module passed to the call, then the module the provider was built with). |
| `retry.py` | `call_with_retry`: exponential backoff with jitter, honours `Retry-After`; the only retry layer. |
| `tool_loop.py` | Runs Python-callable tools and feeds results back until the model stops asking (bounded by `max_tool_rounds`). |
| `structured.py` | JSON-schema helpers, code-fence stripping, `parse_structured` (raises `StructuredOutputError`). |
| `streaming.py` | `StreamAccumulator` (builds events and the final response) and `legacy_stream` (the old `model_response(stream=True)` shape). |
| `reasoning.py` | `return_reasoning` support: `<think>` tag splitting (also across stream chunks) and the `[response, reasoning]` shape. |
| `attachments.py` | Normalises whatever is passed as `uploaded_file` into `TextPart`/`MediaPart`. |
| `client_cache.py` | Process-wide SDK client cache, keyed by a hash of the configuration. |
| `usage.py` | Turns a `Usage` into a cost-tracker transaction. |
| `judge.py` | `JudgeResult` and the LLM-as-a-judge prompt. |
| `module_loader.py` | `prepare_module`: instantiate a module class and load `prompt_path`. |
| `cost_tracker.py`, `cost_summary.py` | Singleton recording tokens and cost, and the exit-time summary table. |
| `providers/` | The provider subpackages. See its README. |
| `utils/` | Local media decoding and adaptation. See its README. |

## How a call flows

```
router.generate(module)
  -> for each model in the chain: build the provider (lazily, via registry)
       provider.generate -> build_request (request_resolver -> GenerationRequest)
         -> run_tool_loop -> _invoke -> call_with_retry(_generate, translate_error)
            -> _finalize (strip <think> tags, parse structured output, empty/blocked checks)
            -> record_usage (cost tracker)
  <- LLMResponse
```

Streaming is the same path through `stream_request`: only opening the stream is retried, and
usage is recorded in a `finally` so it is counted even if the consumer disconnects.

## Structural Rules & Guidelines

1. **200 Lines Limit:** No Python file in this module or its subpackages exceeds 200 lines.
2. **Absolute Imports:** Relative imports (`from .` or `from ..`) are strictly forbidden. All imports must be absolute.
3. **Providers translate; the base class does the rest.** A provider implements `_generate`, `_stream` and `translate_error` and declares `capabilities`. File layout inside a provider package is its own business (only `__init__.py` and `provider.py` are required).
4. **SDKs are imported lazily and SDK retries are off.** `retry.py` is the one retry layer.
