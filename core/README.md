# `core/`

The application layer: everything that defines *what* to ask a model and *how* the
request reaches a provider. Generic infrastructure with no LLM knowledge lives in
`utils/` instead.

## Layout

| Directory | Purpose |
|---|---|
| `llm_models/` | The LLM engine: provider-neutral schemas, routing, providers, retries, cost tracking. |
| `modules/` | Prompt configuration classes. The only place model names belong. |
| `prompts/` | Plain-text prompt bodies loaded by `read_prompt`. |
| `scripts/` | Runnable entry points and manual harnesses. |

Each has its own README with full detail.

## The mental model

Three layers, each ignorant of the one above it:

```
core/modules/     WHAT to ask     - prompt, model choice, fallbacks, sampling, schema, tools
core/llm_models/  HOW to send it  - provider selection, retries, fallback, tool loop, cost
core/prompts/     the prompt text
```

A module is a Pydantic object. You hand it to the router, which resolves the provider
from the model name, constructs the right SDK client, and calls it, falling back down a
chain if anything fails. The router offers `generate()` (a full `LLMResponse`),
`stream()` (normalised `StreamEvent`s) and the original `model_response()` convenience call
(text or a parsed object).

## Minimal example

```python
from core.modules.base import Base
from core.llm_models.router import model_response, upload_media


class SummarisePrompt(Base):
    prompt: str = "Summarise the following document."
    model: str = "gemini/gemini-2.5-flash"
    models: list[str] = ["openai/gpt-4o-mini"]   # fallbacks, tried in order


module = SummarisePrompt()
print(model_response(module))
```

With a file attached:

```python
from utils.io import get_file

media = upload_media(module, get_file("report.pdf"), "application/pdf")
print(model_response(module, uploaded_file=media))
```

Full response, streaming, tools, structured output and multi-turn examples are in the
[root README](../README.md#using-the-core-from-python).

## Rules

**1. Always go through the router.** Use `ModelRouter` or the helpers in `router.py`
(`model_response`, `generate`, `stream`, ...). Never instantiate a provider directly in
application code. The router is what gives you the fallback chain, and it imports SDKs
lazily, so you do not need every provider's package installed to use one of them.

**2. Model names live in `core/modules/`, never in provider code.** They use the
canonical `provider/model` form, e.g. `gemini/gemini-2.5-flash`. Because the provider is
declared rather than guessed, a model released after this code was written works with no
code change and no pricing-CSV row.

**3. Pass module instances.** The router copies the module per attempt; a class is not accepted.

## Adding a feature

| Goal | Where |
|---|---|
| New prompt/task | New class in `core/modules/`, text in `core/prompts/` |
| New LLM backend | New subpackage in `core/llm_models/providers/` (implement `_generate`, `_stream`, `translate_error`, declare `capabilities`), registered in `registry.py` and `model_names.py`. See `llm_models/providers/README.md`. |
| New model on an existing backend | Nothing: just use `provider/new-model-name`. Add a pricing row if you want cost tracked. Provider-specific model rules live in `openai/model_rules.py` and `anthropic/model_traits.py`. |
| New media type | `core/llm_models/utils/media_utils.py` and `media_adapt.py`, plus the provider's media code |
| New provider capability | A `Capability` value, an `OptionalFeatures` method that raises `UnsupportedFeatureError` by default, and overrides in the providers that have it |
| Generic helper with no LLM knowledge | `utils/`, not here |

## Note on `core/workflows/`

This directory is empty. It held a LangGraph judge graph that was removed when
`langchain`/`langgraph` were dropped from the project. Git does not track empty
directories, so it exists only in some working copies and can be deleted.

## Packaging

`core/`, `core/llm_models/`, `core/llm_models/utils/`, `core/modules/` and `core/scripts/`
carry an `__init__.py` with no re-exports, so always import from the concrete module:

```python
from core.llm_models.router import ModelRouter   # yes
from core.llm_models import ModelRouter          # no
```

The exceptions are `core.llm_models.schemas` (re-exports the neutral models, so
`from core.llm_models.schemas import Message, LLMResponse` is the normal form) and
`core.llm_models.providers` (lazily resolves the six provider classes by name).

`core/prompts/` has no `__init__.py`: it is data, not a package.
