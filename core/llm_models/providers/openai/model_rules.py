"""
Every model-dependent rule of the OpenAI provider, in one place.

OpenAI's models differ in what they accept, and the API answers a mismatch
with a 400 rather than ignoring the parameter. These rules strip what a model
would reject so a module written for one model keeps working on another.

Which API a call uses is decided here too, in this order:

1. ``provider_options["api"]`` ("responses" or "chat_completions"), so a
   caller can always force one;
2. the Responses API when the request carries provider-native tools (web
   search, file search, code interpreter, MCP, ... exist only there);
3. the ``api_type`` column of assets/model_pricing.csv;
4. the default: Responses for Responses-only model families, otherwise Chat
   Completions, which is what this provider has always used.
"""

from dataclasses import replace
from typing import Literal

from core.llm_models.cost_tracker import cost_tracker
from core.llm_models.errors import InvalidRequestError
from core.llm_models.model_names import strip_provider_prefix
from core.llm_models.providers.openai.client import PROVIDER_NAME
from core.llm_models.schemas import GenerationRequest

Api = Literal["responses", "chat_completions"]
RESPONSES: Api = "responses"
CHAT_COMPLETIONS: Api = "chat_completions"
API_OPTION: str = "api"

# o-series and the GPT-5 family reason before answering...
REASONING_MODEL_PREFIXES: tuple[str, ...] = ("o1", "o3", "o4", "gpt-5")
# ...except the "chat" snapshots, which are tuned for conversation without it.
NON_REASONING_MARKERS: tuple[str, ...] = ("-chat",)
# Model families served only by the Responses API.
RESPONSES_ONLY_MARKERS: tuple[str, ...] = ("-pro", "deep-research", "codex", "computer-use")

# Reasoning models reject these sampling controls in most configurations.
REASONING_UNSUPPORTED_FIELDS: tuple[str, ...] = (
    "temperature", "top_p", "presence_penalty", "frequency_penalty", "logit_bias", "logprobs", "top_logprobs",
)


def is_reasoning_model(model: str) -> bool:
    name = strip_provider_prefix(model).lower()
    return name.startswith(REASONING_MODEL_PREFIXES) and not any(marker in name for marker in NON_REASONING_MARKERS)


def is_responses_only(model: str) -> bool:
    name = strip_provider_prefix(model).lower()
    return any(marker in name for marker in RESPONSES_ONLY_MARKERS)


def select_api(request: GenerationRequest) -> Api:
    forced = request.options.get(API_OPTION)
    if forced is not None:
        if forced not in (RESPONSES, CHAT_COMPLETIONS):
            raise InvalidRequestError(
                f"provider_options['api'] must be '{RESPONSES}' or '{CHAT_COMPLETIONS}', got {forced!r}.",
                provider=PROVIDER_NAME,
            )
        return forced

    # Native tools exist only on the Responses API, whatever the table says.
    if request.native_tools:
        return RESPONSES

    configured = cost_tracker.get_model_api_type(request.model)
    if configured in (RESPONSES, CHAT_COMPLETIONS):
        return configured
    return RESPONSES if is_responses_only(request.model) else CHAT_COMPLETIONS


def adapt_request(request: GenerationRequest) -> GenerationRequest:
    """
    Returns the request as this model can take it: bare model id, no routing
    option, and no parameter the model is known to reject. Values passed
    explicitly through ``provider_options`` are left alone on purpose.
    """
    options = {name: value for name, value in request.options.items() if name != API_OPTION}
    adapted = replace(request, model=strip_provider_prefix(request.model), options=options)

    if is_reasoning_model(adapted.model):
        return replace(adapted, **{name: None for name in REASONING_UNSUPPORTED_FIELDS})
    # Effort means nothing to a model that does not reason, and the API rejects it.
    return replace(adapted, reasoning=None)


def reasoning_effort(request: GenerationRequest) -> str | None:
    """OpenAI takes an effort name; a numeric token budget has no equivalent."""
    return request.reasoning if isinstance(request.reasoning, str) else None
