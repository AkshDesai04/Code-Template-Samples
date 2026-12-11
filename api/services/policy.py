"""
Server-side policy: which models may be used and how much a request may cost.

Models are always checked in canonical ``provider/model`` form, for every model
of a fallback chain, so an alias prefix ("gemini/" vs "google/") or a fallback
entry cannot slip past the allow-list.
"""

from fnmatch import fnmatchcase
from typing import Any, Iterable

from api.config import Settings
from api.errors import ApiError
from api.security.urls import UnsafeUrlError, check_embedded_urls
from core.llm_models.model_names import PROVIDER_ALIASES, split_model_name
from core.llm_models.registry import registered_providers

# provider_options keys that are always refused, matched at any nesting depth
# after normalising case, "-" and "_" (so "maxOutputTokens" == "max_output_tokens").
# Every adapter merges provider_options last into the SDK call, so any key here
# would silently override a server cap or policy.
DENIED_TRANSPORT_KEYS: frozenset[str] = frozenset({
    "extra_headers", "extra_query", "extra_body", "api_key", "base_url", "api_base", "timeout", "max_retries",
    "http_client", "default_headers", "default_query", "organization", "project", "client",
    "endpoint", "host", "transport", "credentials", "api_version", "location", "prompt_path", "stream",
})
DENIED_POLICY_KEYS: frozenset[str] = frozenset({
    # Output-token caps (MAX_OUTPUT_TOKENS) and count caps (candidates, images).
    "max_tokens", "max_output_tokens", "max_completion_tokens", "num_predict", "max_new_tokens",
    "n", "candidate_count", "number_of_images",
    # Tools bypass ALLOW_NATIVE_TOOLS; models bypass the allow-list.
    "tools", "mcp_servers", "betas", "container", "model", "models",
    # Pricing tier, reasoning controls, self-hosted memory.
    "service_tier", "speed", "thinking", "reasoning", "output_config", "keep_alive", "num_ctx", "num_gpu",
    # Server-side state and provider policy.
    "store", "background", "previous_response_id", "conversation", "cached_content", "safety_settings",
})
# Second line of defence for spelling variants of transport and credential keys.
DENIED_OPTION_FRAGMENTS: tuple[str, ...] = ("header", "url", "key", "secret", "credential", "proxy", "path", "http", "auth")


def _normalise_key(key: object) -> str:
    return str(key).lower().replace("-", "").replace("_", "")


DENIED_OPTION_KEYS: frozenset[str] = frozenset(_normalise_key(key) for key in DENIED_TRANSPORT_KEYS | DENIED_POLICY_KEYS)
MAX_OPTION_DEPTH: int = 16


def canonical_model(name: str) -> str:
    """Returns ``provider/model`` for a name with a known, registered provider prefix."""
    provider, bare = split_model_name(name.strip())
    if provider is None:
        raise ApiError(400, "invalid_model", "Model names must be written as 'provider/model'.")
    if provider not in registered_providers():
        raise ApiError(400, "invalid_model", f"Provider '{provider}' is not available.")
    return f"{provider}/{bare}"


def canonical_pattern(pattern: str) -> str:
    """Lets operators write allow-list patterns with any provider alias ("gemini/*")."""
    prefix, separator, rest = pattern.strip().partition("/")
    provider = PROVIDER_ALIASES.get(prefix.lower())
    return f"{provider}/{rest}" if separator and provider else pattern.strip()


def _allow_everything(settings: Settings) -> bool:
    return not settings.allowed_models and settings.is_development


def check_model_allowed(model: str, settings: Settings) -> None:
    if _allow_everything(settings):
        return
    if not any(fnmatchcase(model, canonical_pattern(pattern)) for pattern in settings.allowed_models):
        raise ApiError(403, "model_not_allowed", f"Model '{model}' is not allowed on this server.")


def check_provider_allowed(provider: str, settings: Settings) -> str:
    """For provider-level calls (files, model listing): some allowed pattern must name the provider."""
    canonical = PROVIDER_ALIASES.get(provider.strip().lower())
    if canonical is None or canonical not in registered_providers():
        raise ApiError(404, "not_found", "Unknown provider.")
    if _allow_everything(settings):
        return canonical
    patterns = (canonical_pattern(pattern).partition("/")[0] for pattern in settings.allowed_models)
    if not any(fnmatchcase(canonical, pattern) for pattern in patterns):
        raise ApiError(403, "provider_not_allowed", f"Provider '{canonical}' is not allowed on this server.")
    return canonical


def resolve_model_chain(model: str | None, models: list[str] | None, settings: Settings) -> list[str]:
    """The canonical, allow-listed chain: ``model``, else ``models``, else DEFAULT_MODEL."""
    requested = [model] if model else list(models or [])
    if not requested and settings.default_model:
        requested = [settings.default_model]
    if not requested:
        raise ApiError(400, "invalid_model", "No model was given and the server has no DEFAULT_MODEL.")
    chain = [canonical_model(name) for name in requested]
    for name in chain:
        check_model_allowed(name, settings)
    return chain


def capped_max_tokens(requested: int | None, settings: Settings) -> int:
    """Defaults to, and never exceeds, MAX_OUTPUT_TOKENS."""
    return min(requested or settings.max_output_tokens, settings.max_output_tokens)


def check_count(name: str, count: int, limit: int) -> None:
    if count > limit:
        raise ApiError(400, "limit_exceeded", f"Too many {name}: {count} given, at most {limit} allowed.")


def _denied_option_keys(options: Any, depth: int = 0) -> Iterable[str]:
    if depth > MAX_OPTION_DEPTH:
        yield "<nesting too deep>"
        return
    if isinstance(options, dict):
        for key, value in options.items():
            lowered = str(key).lower()
            if _normalise_key(key) in DENIED_OPTION_KEYS or any(fragment in lowered for fragment in DENIED_OPTION_FRAGMENTS):
                yield str(key)
            # Values are inspected too, so {"extra_body": {"max_tokens": ...}} names both keys.
            yield from _denied_option_keys(value, depth + 1)
    elif isinstance(options, list):
        for item in options:
            yield from _denied_option_keys(item, depth + 1)


def check_provider_options(options: dict[str, Any] | None, settings: Settings) -> dict[str, Any]:
    if not options:
        return {}
    if not settings.allow_provider_options:
        raise ApiError(403, "feature_disabled", "provider_options are disabled on this server.")
    denied = sorted(set(_denied_option_keys(options)))
    if denied:
        raise ApiError(400, "invalid_request", f"provider_options may not set: {', '.join(denied)}.")
    return options


def check_native_tools(native_tools: list[dict[str, Any]], settings: Settings) -> list[dict[str, Any]]:
    if native_tools and not settings.allow_native_tools:
        raise ApiError(403, "feature_disabled", "native_tools are disabled on this server.")
    try:
        # Native tools such as remote MCP servers carry URLs the provider will call.
        check_embedded_urls(native_tools)
    except UnsafeUrlError as error:
        raise ApiError(400, "invalid_request", f"native_tools: {error}") from error
    return native_tools
