"""
Builds a GenerationRequest from a prompt module and call-time overrides.

Precedence for every setting is: explicit kwargs, then the module handed to the
call, then the module the provider was constructed with. This is the only place
that rule is implemented.
"""

from typing import Any, Optional

from core.llm_models.attachments import coerce_attachments
from core.llm_models.errors import InvalidRequestError
from core.llm_models.schemas.content import Message
from core.llm_models.schemas.request import GenerationRequest
from core.llm_models.schemas.tools import ToolChoice, ToolSet

SYSTEM_PROMPT_SEPARATOR: str = "\n\n"

# Neutral request field -> (module attribute, *kwarg-only aliases).
ALIASES: dict[str, tuple[str, ...]] = {
    "structure": ("structure", "schema"),
    "stop": ("stop_sequences", "stop"),
    "reasoning": ("reasoning_budget", "reasoning_effort", "reasoning_level"),
    "tools": ("tools", "function"),
    "max_attempts": ("max_retries",),
}

# Fields copied straight across under their own name.
DIRECT_FIELDS: tuple[str, ...] = (
    "response_mime_type", "stream", "candidate_count",
    "temperature", "top_p", "top_k", "max_tokens", "seed",
    "presence_penalty", "frequency_penalty", "logit_bias", "logprobs", "top_logprobs",
    "return_reasoning", "parallel_tool_calls", "max_tool_rounds",
    "cache_prompt", "cache_key", "cached_content",
    "service_tier", "safety_settings", "return_citations",
    "search_domain_filter", "search_recency_filter", "user", "metadata", "timeout",
)


class _Settings:
    """Looks a setting up across kwargs and the modules, in precedence order."""

    def __init__(self, kwargs: dict, *modules: Any):
        self._kwargs = kwargs
        self._modules = [module for module in modules if module is not None]

    def get(self, name: str, *kwarg_aliases: str) -> Any:
        """
        ``name`` is the module attribute; ``kwarg_aliases`` are extra spellings
        accepted only as call-time kwargs (a module attribute lookup under an
        alias could hit an unrelated attribute such as pydantic's ``schema``).
        """
        for key in (name, *kwarg_aliases):
            if self._kwargs.get(key) is not None:
                return self._kwargs[key]
        for module in self._modules:
            value = getattr(module, name, None)
            if value is not None:
                return value
        return None


def _as_list(value: Any) -> Optional[list]:
    if value is None:
        return None
    return [value] if isinstance(value, str) else list(value)


def _build_messages(settings: _Settings, uploaded_file: Any) -> tuple[list[Message], Optional[str]]:
    """Returns (conversation, system prompt). System turns are hoisted out."""
    history = [Message.model_validate(message) for message in settings.get("messages") or []]
    system_parts = [settings.get("system_prompt")]
    conversation: list[Message] = []

    for message in history:
        if message.role == "system":
            system_parts.append(message.text)
        else:
            conversation.append(message)

    prompt = settings.get("prompt")
    attachments = coerce_attachments(uploaded_file)
    if attachments:
        # Media goes before the text: providers recommend that order.
        media = [part for part in attachments if part.type != "text"]
        texts = [part.text for part in attachments if part.type == "text"]
        prompt_text = "\n\n".join(filter(None, [prompt, *texts]))
        content = media + ([{"type": "text", "text": prompt_text}] if prompt_text else [])
        conversation.append(Message(role="user", content=content))
    elif prompt:
        conversation.append(Message(role="user", content=prompt))

    if not conversation:
        raise InvalidRequestError("Nothing to send: provide a prompt, messages, or an attachment.")

    system = SYSTEM_PROMPT_SEPARATOR.join(part for part in system_parts if part)
    return conversation, system or None


def resolve_request(
    module: Any,
    uploaded_file: Any = None,
    *,
    defaults: Any = None,
    default_model: Optional[str] = None,
    **kwargs: Any,
) -> GenerationRequest:
    """Resolves one call into a GenerationRequest (see module docstring)."""
    settings = _Settings(kwargs, module, defaults)

    model = kwargs.get("model") or default_model or settings.get("model")
    if not model:
        raise InvalidRequestError("No model specified for this call.")

    messages, system = _build_messages(settings, uploaded_file)
    tool_set = ToolSet.build(settings.get(*ALIASES["tools"]))

    options = dict(getattr(defaults, "provider_options", None) or {})
    options.update(getattr(module, "provider_options", None) or {})
    options.update(kwargs.get("provider_options") or {})

    request = GenerationRequest(
        model=model,
        messages=messages,
        system=system,
        module_name=type(module).__name__,
        structure=settings.get(*ALIASES["structure"]),
        stop=_as_list(settings.get(*ALIASES["stop"])),
        reasoning=settings.get(*ALIASES["reasoning"]),
        tools=tool_set.definitions,
        native_tools=tool_set.native,
        tool_handlers=tool_set.handlers,
        tool_choice=ToolChoice.coerce(settings.get("tool_choice")),
        options=options,
    )

    for name in DIRECT_FIELDS:
        value = settings.get(name)
        if value is not None:
            setattr(request, name, value)

    max_attempts = settings.get(*ALIASES["max_attempts"])
    if max_attempts is not None:
        request.max_attempts = max(1, int(max_attempts))

    return request
