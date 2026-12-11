"""
Every model-dependent rule of the Anthropic provider, in one table.

Claude model generations differ in ways that turn a valid request into a 400:
how thinking is configured, whether it can be switched off, which effort levels
exist, whether a tool call can be forced and whether JSON-schema output is
available. Request building asks ``traits_for(model)`` instead of comparing
model names, so supporting a new model is one row here.

Source: the Claude API skill docs (shared/models.md, shared/model-migration.md,
shared/error-codes.md, shared/tool-use-concepts.md) as of API version
2026-10-21. That API version rejects ``temperature`` / ``top_p`` / ``top_k`` on
every model, so no row carries a sampling flag: the request builder never
sends them.
"""

from dataclasses import dataclass
from typing import Literal, Optional

from core.llm_models.model_names import strip_provider_prefix

ThinkingStyle = Literal["adaptive", "budget"]
# How a model that thinks by default is told not to: an explicit "disabled",
# Sonnet 5.5's "between_tools", or None when it cannot stop thinking at all.
ThinkingOff = Optional[Literal["disabled", "between_tools"]]

EFFORT_LADDER: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
FULL_EFFORTS: frozenset = frozenset(EFFORT_LADDER)
NO_XHIGH_EFFORTS: frozenset = frozenset({"low", "medium", "high", "max"})
BASIC_EFFORTS: frozenset = frozenset({"low", "medium", "high"})
NO_EFFORTS: frozenset = frozenset()

CURRENT_MAX_OUTPUT_TOKENS: int = 128_000
HAIKU_4_5_MAX_OUTPUT_TOKENS: int = 64_000
LEGACY_MAX_OUTPUT_TOKENS: int = 32_000


@dataclass(frozen=True)
class ModelTraits:
    family: str
    thinking: ThinkingStyle
    efforts: frozenset
    thinks_by_default: bool
    thinking_off: ThinkingOff
    # Models whose ``display`` default is "omitted" need "summarized" sent to
    # return any thinking text; the 4.6 line and budget models summarise anyway.
    summarized_display_opt_in: bool
    forced_tool_choice: bool
    structured_outputs: bool
    max_output_tokens: int = CURRENT_MAX_OUTPUT_TOKENS


# Newest restrictions: thinking always on, forced tool_choice is a 400.
ALWAYS_THINKING_NO_FORCING = ModelTraits(
    family="always-thinking", thinking="adaptive", efforts=FULL_EFFORTS, thinks_by_default=True, thinking_off=None,
    summarized_display_opt_in=True, forced_tool_choice=False, structured_outputs=True,
)
# Claude Fable 5 / Mythos 5: thinking always on, forced tool_choice still accepted.
ALWAYS_THINKING = ModelTraits(
    family="always-thinking-forcing", thinking="adaptive", efforts=FULL_EFFORTS, thinks_by_default=True, thinking_off=None,
    summarized_display_opt_in=True, forced_tool_choice=True, structured_outputs=True,
)
# Claude Sonnet 5.5: "disabled" is a 400; "between_tools" (effort <= high) turns thinking off.
SONNET_5_5 = ModelTraits(
    family="sonnet-5.5", thinking="adaptive", efforts=FULL_EFFORTS, thinks_by_default=True, thinking_off="between_tools",
    summarized_display_opt_in=True, forced_tool_choice=False, structured_outputs=True,
)
# Claude Opus 5, Sonnet 5, Haiku 5.5: thinking on by default, "disabled" accepted at effort <= high.
THINKING_DEFAULT_ON = ModelTraits(
    family="thinking-default-on", thinking="adaptive", efforts=FULL_EFFORTS, thinks_by_default=True, thinking_off="disabled",
    summarized_display_opt_in=True, forced_tool_choice=True, structured_outputs=True,
)
# Claude Opus 4.7 / 4.8: adaptive only, no thinking unless requested, display omitted by default.
OPUS_4_7 = ModelTraits(
    family="opus-4.7", thinking="adaptive", efforts=FULL_EFFORTS, thinks_by_default=False, thinking_off="disabled",
    summarized_display_opt_in=True, forced_tool_choice=True, structured_outputs=True,
)
# Claude Opus 4.6 / Sonnet 4.6: adaptive recommended, no xhigh, summaries returned by default.
GEN_4_6 = ModelTraits(
    family="gen-4.6", thinking="adaptive", efforts=NO_XHIGH_EFFORTS, thinks_by_default=False, thinking_off="disabled",
    summarized_display_opt_in=False, forced_tool_choice=True, structured_outputs=True,
)
# Claude Opus 4.5: manual thinking budgets, effort low/medium/high.
OPUS_4_5 = ModelTraits(
    family="opus-4.5", thinking="budget", efforts=BASIC_EFFORTS, thinks_by_default=False, thinking_off="disabled",
    summarized_display_opt_in=False, forced_tool_choice=True, structured_outputs=True,
)
# Claude Haiku 4.5: manual thinking budgets only, no effort parameter.
HAIKU_4_5 = ModelTraits(
    family="haiku-4.5", thinking="budget", efforts=NO_EFFORTS, thinks_by_default=False, thinking_off="disabled",
    summarized_display_opt_in=False, forced_tool_choice=True, structured_outputs=True,
    max_output_tokens=HAIKU_4_5_MAX_OUTPUT_TOKENS,
)
# Retired generations: no structured outputs, so JSON is requested in the prompt.
LEGACY = ModelTraits(
    family="legacy", thinking="budget", efforts=NO_EFFORTS, thinks_by_default=False, thinking_off="disabled",
    summarized_display_opt_in=False, forced_tool_choice=True, structured_outputs=False,
    max_output_tokens=LEGACY_MAX_OUTPUT_TOKENS,
)

# First matching prefix wins, so a more specific id must come before its stem
# ("claude-fable-5-1" before "claude-fable-5"). Dated ids match their alias.
FAMILIES: tuple[tuple[tuple[str, ...], ModelTraits], ...] = (
    (("claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-1", "claude-mythos-5-2", "claude-opus-5-5"),
     ALWAYS_THINKING_NO_FORCING),
    (("claude-fable-5", "claude-mythos-5"), ALWAYS_THINKING),
    (("claude-sonnet-5-5",), SONNET_5_5),
    (("claude-opus-5", "claude-sonnet-5", "claude-haiku-5-5"), THINKING_DEFAULT_ON),
    (("claude-opus-4-7", "claude-opus-4-8"), OPUS_4_7),
    (("claude-opus-4-6", "claude-sonnet-4-6"), GEN_4_6),
    (("claude-opus-4-5",), OPUS_4_5),
    (("claude-haiku-4-5",), HAIKU_4_5),
    (("claude-3", "claude-2", "claude-instant", "claude-sonnet-4", "claude-opus-4"), LEGACY),
)

# An id no row knows is assumed to be newer than the table. The newest
# restrictions are the safe subset: thinking is never "disabled" (lowest effort
# instead) and tool calls are never forced.
UNKNOWN_MODEL_TRAITS: ModelTraits = ALWAYS_THINKING_NO_FORCING


def traits_for(model: str) -> ModelTraits:
    bare = strip_provider_prefix(model).lower()
    for prefixes, traits in FAMILIES:
        if bare.startswith(prefixes):
            return traits
    return UNKNOWN_MODEL_TRAITS
