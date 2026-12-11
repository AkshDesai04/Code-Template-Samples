# Tests

Two kinds of tests live here:

- **The offline suite** (everything except `test_live_*.py`). SDK calls are mocked, no key or
  network is needed, and it is what CI runs. A plain `pytest` runs only this.
- **The live suites** (`test_live_*.py`). They call real, paid provider APIs (OpenAI and Google
  Gemini) and are **skipped unless `RUN_LIVE_TESTS=1`**.

## Running

From the project root:

```bash
python -m pytest                          # offline suite
python -m pytest -m providers             # one area, by marker
python -m pytest tests/test_router.py     # one file
```

```bash
RUN_LIVE_TESTS=1 python -m pytest -m live            # all live tests
RUN_LIVE_TESTS=1 python -m pytest -m "live and openai"
```

In PowerShell set the variable first: `$env:RUN_LIVE_TESTS = "1"`.

The gate is in `conftest.py`: any file whose name starts with `test_live_` gets the `live`
marker, and unless `RUN_LIVE_TESTS` is exactly `1` it is skipped with a message saying why.
That is what guarantees an unconfigured `pytest` can never spend money.

`conftest.py` also does the following for every test:

- Patches `core.llm_models.retry.backoff_delay` to return zero, so retry tests do not wait.
- Clears the process-wide SDK client cache before and after, so mocks do not leak between tests.
- Provides a `scripted_provider` fixture: a factory for `ScriptedProvider`, an `LLMProvider`
  that replays scripted `LLMResponse` objects (or raises scripted errors) and records the
  requests it received. Use it to test base-class behaviour without any SDK.

## Markers

Declared in `pytest.ini`:

| Marker | Covers |
|---|---|
| `unit` | Unit tests for core functions and utilities |
| `env` | Environment variable and secrets manager tests |
| `io` | File operations and I/O utility tests |
| `logging` | Logger and Lambda logger tests |
| `s3` | S3 client and storage operation tests |
| `db` | Database connectors and router tests |
| `concurrency` | Parallel executor and multithreading tests |
| `document` | Document and MarkItDown conversion tests |
| `llm` | Model router, `Base` module, pricing and cost tracker tests |
| `providers` | Provider implementation tests (Gemini, OpenAI, Anthropic, Ollama, vLLM, Perplexity) |
| `media` | Video frame extraction, PDF parsing and media utility tests |
| `api` | FastAPI layer tests (auth, limits, routing, error envelopes) |
| `live` | Calls a paid provider API. Skipped unless `RUN_LIVE_TESTS=1` |
| `openai` | Live OpenAI integration tests |
| `gemini` | Live Gemini integration tests |

## The offline suite

| Files | Covers |
|---|---|
| `test_api_chat.py`, `test_api_endpoints.py`, `test_api_errors.py`, `test_api_helpers.py`, `test_api_limits.py`, `test_api_security.py`, `test_api_streaming.py` | The FastAPI service in `api/`: chat, the other endpoints, the error envelope, auth, allow-list, rate and size limits, SSRF rules, SSE streaming |
| `test_base_module.py`, `test_base_provider.py`, `test_llm_support.py`, `test_request_resolver.py`, `test_router.py`, `test_model_names.py`, `test_model_selection.py`, `test_reasoning.py`, `test_cost_tracker.py`, `test_cost_summary.py` | `Base`, the provider contract, retries, tool loop, structured output, streaming, request resolution, routing and fallback, naming, cost tracking |
| `test_provider_gemini*.py`, `test_provider_openai*.py`, `test_provider_anthropic*.py`, `test_provider_ollama*.py`, `test_provider_vllm*.py`, `test_provider_perplexity.py` | Each provider, with its SDK mocked |
| `test_media_utils.py` | PDF text and video frame extraction |
| `test_env_ops.py`, `test_aws_secrets.py`, `test_gemini_credentials.py`, `test_file_ops.py`, `test_logging.py`, `test_parallel_executor.py`, `test_s3.py`, `test_db_connectors.py`, `test_vector_utils.py`, `test_markitdown.py` | The `utils/` packages |

CI (`.github/workflows/ci.yml`) runs this suite on Python 3.11 and 3.12 with placeholder
credentials, then checks that no Python file exceeds 200 lines.

## The live suites

### Environment

Put real keys in `.env` (or the environment):

```env
KEY_LOCATION=LOCAL
OPEN_AI_KEY=sk-proj-...
GEMINI_KEY_TYPE=GEMINI_KEY
GEMINI_KEY=...
```

The OpenAI key variable is `OPEN_AI_KEY`, the name the provider reads (`OPENAI_API_KEY` is not
used).

### Cost and model constraints

To prevent unnecessary API expenses, models with high output costs (more than $40 per 1M
tokens) or `pro` pricing are excluded from the OpenAI suite:

- Excluded: `gpt-5.4-pro`, `gpt-5.2-pro`, `gpt-5-pro`, `o1-pro`, `o1`, `gpt-4-0613`.
- Included: `gpt-5.4`, `gpt-4o`, `gpt-4o-mini`, `o3-mini`, `o4-mini`, `gpt-5-mini`.

Every run still spends real money. Check the cost table the tracker prints at exit.

### OpenAI modules

| File | Suite | Coverage |
|---|---|---|
| `test_live_openai_models.py` | Standard models | `gpt-5.4`, `gpt-4o`, `gpt-4o-mini`, `gpt-5-mini` on short and large inputs and Pydantic schema validation |
| | Reasoning models | Reasoning budgets (`low`, `medium`) on `o3-mini` and `o4-mini` |
| | Streaming and judge | Streaming on `gpt-4o-mini`, `evaluate_response` with `gpt-5.4` |
| | Router fallback | `non-existent-model-xyz` falling back to `gpt-4o-mini` |
| | Tool calling | Python-callable tools executed by the tool loop |
| `test_live_openai_embeddings.py` | Short, large, batch and options | `text-embedding-3-small`, `text-embedding-3-large`, `text-embedding-ada-002` across file formats, array inputs and reduced dimensions |
| `test_live_openai_multimodal.py` | Single, dual and quad media | PNG, JPEG, WAV and PDF inputs, alone and combined with a text prompt |

The Gemini files (`test_live_gemini_models.py`, `test_live_gemini_embeddings.py`,
`test_live_gemini_multimodal.py`) follow the same structure for Gemini models, embeddings and
media.

### Parallel runners

`tests/run_parallel_openai_tests.py` and `tests/run_parallel_gemini_tests.py` run the live
test functions concurrently (8 threads) and print a pass/fail report:

```bash
python -m tests.run_parallel_openai_tests
python -m tests.run_parallel_gemini_tests
```

**These do not honour `RUN_LIVE_TESTS`.** They call the test functions directly, outside pytest,
so running them always spends money.
