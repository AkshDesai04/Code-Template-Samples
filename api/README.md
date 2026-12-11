# `api/`

A FastAPI application that exposes the provider-neutral LLM core over HTTP. It adds
authentication, a model allow-list, spend and size limits, rate limiting and a uniform error
format on top of `core/llm_models/`. It contains no provider code: every call goes through
`core.llm_models.router`.

```bash
uvicorn api.main:app                      # serves the module-level app
```

```python
from api.config import Settings
from api.main import create_app

app = create_app(Settings(environment="development", api_keys="a-long-random-test-key"))
```

`create_app()` raises at startup when authentication is not configured, so a misconfigured
server never begins listening. `api.main.app` is built on first access (PEP 562), so importing
`create_app` in tests does not need production configuration.

For the project-wide picture, the security summary and Docker usage, see the
[root README](../README.md).

## Endpoints

All `/v1/*` routes and `/ready` require an API key, sent as `Authorization: Bearer <key>` or
`X-API-Key: <key>`. `/health` does not.

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness. Unauthenticated, not rate limited, says nothing beyond `{"status": "ok"}`. |
| `GET /ready` | Configuration check only (authentication configured, model allow-list set or development, `DEFAULT_MODEL` usable). 200 or 503. Never calls a provider. |
| `GET /v1/providers` | Registered providers and the capabilities each class declares. Needs no credentials; a provider whose SDK fails to import is reported as `available: false`. |
| `GET /v1/models?provider=` | The provider's own model list, fetched with the server's credentials. The provider must match the allow-list. |
| `POST /v1/chat` | One generation. JSON body, JSON `LLMResponse` back, or Server-Sent Events when `"stream": true`. |
| `POST /v1/chat/upload` | Multipart: a `request` field holding the same JSON as `/v1/chat`, plus one or more `files`. The files are attached to the final user turn. |
| `POST /v1/tokens/count` | The chat body in, `{"model", "input_tokens"}` out. No generation. |
| `POST /v1/embeddings` | `{"model", "input": str or list, "dimensions"?, "task_type"?}`. Always returns `{"model", "embeddings"}`, one vector per input (a single string gives a single flat vector). |
| `POST /v1/images/generations` | `{"model", "prompt", "n"?, "size"?}`. Returns `{"model", "images": [MediaPart...]}`. |
| `POST /v1/audio/speech` | `{"model", "input", "voice"?, "format"?, "speed"?}`. Returns the audio bytes. |
| `POST /v1/audio/transcriptions` | Multipart: `file`, `model`, optional `language`. Audio or video files only. |
| `POST /v1/files` | Multipart: `file`, `provider`. Stores the file with the provider's Files API; 201 with a `FileReference`. |
| `DELETE /v1/files/{provider}/{file_id}` | Deletes a provider file; 204. |

Providers that lack a capability answer 501 with error type `unsupported_feature`.

### Chat request body

`extra="forbid"`: any field not listed here (`prompt_path`, `timeout`, `max_retries`,
`api_key`, `base_url`, ...) is rejected with 422.

| Field | Notes |
|---|---|
| `model` or `models` | `provider/model`, or a fallback chain of up to 5. Not both. With neither, `DEFAULT_MODEL` is used. |
| `prompt`, `messages`, `system_prompt` | At least one of `prompt` and `messages` is required. Messages use the core `Message` shape (parts: `text`, `image`/`audio`/`video`/`document` with `data`, `url` or `file_id`, `tool_call`, `tool_result`). |
| `temperature`, `top_p`, `top_k`, `max_tokens`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`, `candidate_count` | Bounded. `max_tokens` defaults to and is capped at `MAX_OUTPUT_TOKENS`. |
| `reasoning`, `return_reasoning` | An effort name (`none` ... `max`) or a token budget. |
| `response_format` | `"none"`, `"json"`, or a JSON-schema object (the result comes back in `parsed`). |
| `tools`, `tool_choice`, `parallel_tool_calls` | Tool declarations only. The server never executes tools. |
| `native_tools` | Provider-native tools. Needs `ALLOW_NATIVE_TOOLS=true`. |
| `cache_prompt` | `false`, `true`, `"5m"` or `"1h"`. |
| `stream` | `true` for Server-Sent Events. |
| `provider_options` | Needs `ALLOW_PROVIDER_OPTIONS=true`; keys that could redirect traffic or change credentials are refused. |

### Tool use over HTTP

When the model asks for a tool, the response has `finish_reason: "tool_calls"` and a
`tool_calls` list. Send a follow-up request whose `messages` contain the assistant message
exactly as returned (`message`, including `provider_content`, which reasoning models need
replayed) followed by a `role: "tool"` message holding `tool_result` parts.

### Streaming

The body is `text/event-stream`. Each event is named after its type (`text`, `reasoning`,
`tool_call`, `citation`, `usage`, `done`) and carries one JSON `data:` line without the
`type` key. `done` carries the assembled `response`. Failures before the first event return a
normal HTTP error (and the fallback chain applies up to that point). A failure after the
response has started is sent as a final `error` event with the same envelope as below. The
status is already 200 by then, so clients must watch for it.

## Errors

Every failure uses one envelope:

```json
{"error": {"type": "model_not_allowed", "message": "...", "request_id": "..."}}
```

`provider` is added for upstream errors and `details` (location, message, type only, never the
submitted values) for 422 validation errors. Types in use: `authentication_error` (401),
`permission_denied` / `model_not_allowed` / `provider_not_allowed` / `feature_disabled` (403),
`not_found` (404), `invalid_request` / `invalid_model` / `limit_exceeded` (400),
`request_too_large` (413), `unsupported_media_type` (415), `validation_error` (422),
`rate_limited` (429), `unsupported_feature` (501), `upstream_error` (502),
`upstream_timeout` (504), `internal_error` (500), plus `content_filter` and
`model_not_found` for the corresponding provider errors.

Provider errors are re-classified before they leave the server. The provider rejecting the
server's own credentials is reported as the same opaque 502 as an outage, and unexpected
exceptions only ever show a generic message; the detail goes to the server log next to the
request id. The id is also returned in the `X-Request-ID` header. A caller-supplied
`X-Request-ID` is echoed only if it is 8 to 64 characters of `A-Za-z0-9._-`.

## Configuration (`config.py`)

Read from the environment and `.env`. The defaults fail closed. See
[`.env.example`](../.env.example) for the commented list.

| Variable | Default | Meaning |
|---|---|---|
| `ENVIRONMENT` | `production` | `development`, `staging` or `production`. Unset means production. |
| `API_KEYS` | none | Comma-separated client keys, each at least 16 characters. Resolved through `utils.env.get_secret`, so it follows `KEY_LOCATION` (and AWS Secrets Manager). |
| `API_AUTH_DISABLED` | `false` | Local development only. Refused when `ENVIRONMENT=production`. |
| `DEFAULT_MODEL` | none | Used when a request names no model. |
| `ALLOWED_MODELS` | empty | Comma-separated `fnmatch` globs on `provider/model` (any provider alias works in a pattern). Empty denies everything outside development. |
| `MAX_OUTPUT_TOKENS` | 4096 | Default and ceiling for `max_tokens`. |
| `MAX_MESSAGES`, `MAX_TOOLS`, `MAX_EMBEDDING_INPUTS`, `MAX_CANDIDATE_COUNT`, `MAX_IMAGE_COUNT` | 100, 32, 128, 1, 4 | Per-request count limits (400 `limit_exceeded`). |
| `LLM_TIMEOUT_SECONDS`, `LLM_MAX_ATTEMPTS` | 120, 2 | Set by the server on every module; clients cannot change them. `LLM_MAX_ATTEMPTS` is the total number of attempts, including the first. |
| `AUTH_FAILURES_PER_MINUTE` | 10 | Failed authentications per client IP per minute before 429. |
| `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_MAX_CLIENTS` | 60, 10000 | Token bucket per API key (per client IP when auth is disabled). 0 disables. |
| `MAX_REQUEST_BYTES`, `MAX_UPLOAD_BYTES`, `MAX_UPLOAD_FILES` | 25 MiB, 10 MiB, 4 | Whole-body, per-file and file-count limits. |
| `ALLOWED_UPLOAD_MIME_TYPES` | images, PDF, text, common audio and video | Compared with the declared content type. |
| `ALLOW_REMOTE_MEDIA_URLS`, `ALLOW_PROVIDER_OPTIONS`, `ALLOW_NATIVE_TOOLS` | `false` | Client escape hatches. |
| `CORS_ALLOW_ORIGINS`, `CORS_ALLOW_CREDENTIALS` | none, `false` | CORS is off when no origin is listed. `*` with credentials is refused at startup. |
| `ALLOWED_HOSTS` | empty | When set, enables Starlette's trusted-host check. |
| `TRUST_PROXY_HEADERS` | `false` | Use the right-most `X-Forwarded-For` entry as the client address. Only affects the per-IP rate-limit bucket used when auth is disabled. |
| `DOCS_ENABLED` | unset | OpenAPI UI at `/docs`. Unset means on outside production. ReDoc is never served. |

## Layout

| Path | Purpose |
|---|---|
| `main.py` | `create_app`, middleware order, router registration. |
| `config.py` | `Settings`. |
| `dependencies.py` | `authorize`: reuses the middleware's authentication verdict, then rate limits per key. |
| `errors.py` | `ApiError`, the error envelope, provider-error classification. |
| `middleware/request_context.py` | Request id, access log, last-resort 500. |
| `security/` | `auth.py`, `auth_middleware.py` (rejects unauthenticated requests before the body is read and throttles failures per IP), `rate_limit.py`, `body_limit.py`, `headers.py`, `urls.py` (SSRF rules). |
| `schemas/` | Strict request models (`chat.py`, `content.py`, `media.py`). |
| `services/` | `llm.py` (the single seam to the core), `module_factory.py` (request to `Base` module), `policy.py` (allow-list, caps, option denylist), `sse.py`, `uploads.py`, `serialization.py`. |
| `routers/` | One module per resource. |

Middleware, outermost first: security headers, request context, CORS, trusted hosts, body-size
limit, routes.

## Security notes

- API keys are compared as SHA-256 digests with `hmac.compare_digest` against every configured
  key. Callers appear in logs and rate-limit buckets only as `key_<12 hex chars>`.
- The access log records method, path, status, duration and caller id. It never records bodies,
  query strings or headers, and the core does not log prompts or model output. Provider error
  messages are logged, and a provider may occasionally quote part of a request in one.
- URLs in requests (`url` media parts, `file_id` values that look like URLs, URLs inside
  `provider_content` and `native_tools`) must be `https` with a public host. Localhost,
  private, loopback and link-local addresses, numeric hosts and credentials in the URL are
  refused. The check is on the text of the URL: host names are not resolved, so a public name
  that resolves to an internal address is not caught. Remote media URLs are off by default for
  that reason.
- Files uploaded through `/v1/files` live under the server's own provider account and the API
  keeps no record of which key uploaded what. Any caller with a valid key can reference or
  delete any file id it knows. Add ownership tracking before using these routes in a
  multi-tenant deployment.
- The rate limiter lives in process memory. With several workers or replicas each enforces the
  limit on its own.
- The server speaks plain HTTP. Terminate TLS in front of it. `Strict-Transport-Security` is
  added in production only.
