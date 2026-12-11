"""
GenerationRequest -> vLLM Chat Completions arguments.
"""

from dataclasses import replace

from core.llm_models.providers.openai_compat import ChatDialect, build_chat_kwargs
from core.llm_models.providers.vllm.config import PROVIDER_NAME
from core.llm_models.schemas import GenerationRequest

# vLLM takes images, video and audio as content blocks; documents are
# converted to text locally by the shared media adapter.
VLLM_DIALECT = ChatDialect(
    provider=PROVIDER_NAME,
    supported_media=frozenset({"image", "video", "audio"}),
    split_think_tags=True,
    extra_body_fields={"top_k": "top_k"},
)
# vLLM has no effort levels: a model either thinks or it does not.
THINKING_OFF_VALUES: frozenset = frozenset({"none", "0"})
TEMPLATE_KWARGS_OPTION: str = "chat_template_kwargs"
THINKING_TEMPLATE_KEY: str = "enable_thinking"


def apply_thinking_toggle(request: GenerationRequest) -> GenerationRequest:
    """
    Maps the neutral ``reasoning`` setting onto the chat template switch that
    reasoning models read. Caller-supplied template kwargs win, and models whose
    template ignores the key are unaffected.
    """
    if request.reasoning is None:
        return request
    enabled = str(request.reasoning).lower() not in THINKING_OFF_VALUES
    template_kwargs = {THINKING_TEMPLATE_KEY: enabled, **request.option(TEMPLATE_KWARGS_OPTION, {})}
    return replace(request, options={**request.options, TEMPLATE_KWARGS_OPTION: template_kwargs})


def build_kwargs(request: GenerationRequest) -> dict:
    return build_chat_kwargs(apply_thinking_toggle(request), VLLM_DIALECT)
