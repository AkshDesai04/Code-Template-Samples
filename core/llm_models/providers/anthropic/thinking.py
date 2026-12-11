"""
Maps the neutral ``reasoning`` setting onto Anthropic's thinking controls.

``reasoning`` is an effort name (none/minimal/low/medium/high/xhigh/max) or a
token budget. Current models take ``thinking: {"type": "adaptive"}`` with depth
set by ``output_config.effort``; older ones take a manual ``budget_tokens``.
Either spelling is translated to whatever the target model accepts, using the
rules in ``model_traits``.

A caller's ``max_tokens`` is a hard cap: a manual thinking budget is fitted
under it, or thinking is dropped, but the cap is never raised. Only when the
request leaves ``max_tokens`` unset may the planner choose a larger value.
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Union

from utils.logging import get_logger
from core.llm_models.errors import InvalidRequestError
from core.llm_models.providers.anthropic.model_traits import EFFORT_LADDER, ModelTraits

logger = get_logger("AnthropicThinking")

NO_REASONING: str = "none"
# Anthropic has no "minimal" level; "low" is the closest it gets.
EFFORT_ALIASES: dict[str, str] = {"minimal": "low"}

# Manual budgets for budget-style models, by effort name.
MIN_BUDGET_TOKENS: int = 1024
EFFORT_BUDGETS: dict[str, int] = {
    "low": 2048, "medium": 4096, "high": 8192, "xhigh": 16384, "max": 32000,
}
# The API rejects budget_tokens >= max_tokens; leave this much room for the answer.
ANSWER_HEADROOM_TOKENS: int = 4096
# Under a caller's cap the answer keeps half the tokens, up to the headroom
# above and never less than this.
MIN_ANSWER_TOKENS: int = 1024

# A token budget sent to an adaptive model picks the effort whose budget it
# reaches (the inverse of EFFORT_BUDGETS).
BUDGET_EFFORT_THRESHOLDS: tuple[tuple[int, str], ...] = tuple(
    (budget, effort) for effort, budget in reversed(EFFORT_BUDGETS.items())
)


@dataclass
class ThinkingPlan:
    """The request fields thinking contributes, plus the adjusted max_tokens."""

    thinking: Optional[dict] = None
    output_config: dict = field(default_factory=dict)
    max_tokens: int = 0


def _effort_for_budget(budget: int) -> str:
    for threshold, effort in BUDGET_EFFORT_THRESHOLDS:
        if budget >= threshold:
            return effort
    return EFFORT_LADDER[0]


def _normalise(reasoning: Union[int, str]) -> Union[int, str]:
    if isinstance(reasoning, int) and not isinstance(reasoning, bool):
        return NO_REASONING if reasoning <= 0 else reasoning
    effort = str(reasoning).strip().lower()
    effort = EFFORT_ALIASES.get(effort, effort)
    if effort != NO_REASONING and effort not in EFFORT_LADDER:
        raise InvalidRequestError(f"Unknown reasoning setting '{reasoning}'.", provider="anthropic")
    return effort


def supported_effort(effort: str, traits: ModelTraits) -> Optional[str]:
    """The highest level the model offers that does not exceed ``effort``."""
    ceiling = EFFORT_LADDER.index(effort)
    offered = [level for level in EFFORT_LADDER[: ceiling + 1] if level in traits.efforts]
    if offered:
        return offered[-1]
    return next((level for level in EFFORT_LADDER if level in traits.efforts), None)


def _adaptive(effort: str, traits: ModelTraits, return_reasoning: bool) -> ThinkingPlan:
    thinking: dict[str, Any] = {"type": "adaptive"}
    if return_reasoning and traits.summarized_display_opt_in:
        thinking["display"] = "summarized"
    level = supported_effort(effort, traits)
    return ThinkingPlan(thinking=thinking, output_config={"effort": level} if level else {})


def _switched_off(traits: ModelTraits, model: str) -> ThinkingPlan:
    if not traits.thinks_by_default:
        return ThinkingPlan()
    if traits.thinking_off is not None:
        return ThinkingPlan(thinking={"type": traits.thinking_off})
    # Thinking cannot be disabled on this model; the lowest effort is the
    # closest honest answer to "no reasoning".
    logger.debug(f"{model} always thinks; using the lowest effort instead of disabling it.")
    return ThinkingPlan(output_config={"effort": EFFORT_LADDER[0]})


def _budgeted(budget: int, effort: Optional[str], traits: ModelTraits, max_tokens: int, capped: bool) -> ThinkingPlan:
    level = supported_effort(effort, traits) if effort else None
    output_config = {"effort": level} if level else {}
    budget = max(MIN_BUDGET_TOKENS, budget)
    if capped:
        answer_room = max(MIN_ANSWER_TOKENS, min(ANSWER_HEADROOM_TOKENS, max_tokens // 2))
        budget = min(budget, max_tokens - answer_room)
        if budget < MIN_BUDGET_TOKENS:
            # Raising the cap would bill more than the caller allowed; answer without thinking instead.
            logger.debug(f"max_tokens={max_tokens} leaves no room for a {MIN_BUDGET_TOKENS}-token thinking budget; "
                         "thinking is off for this request.")
            return ThinkingPlan(output_config=output_config, max_tokens=max_tokens)
        return ThinkingPlan(thinking={"type": "enabled", "budget_tokens": budget},
                            output_config=output_config, max_tokens=max_tokens)
    budget = min(budget, traits.max_output_tokens - ANSWER_HEADROOM_TOKENS)
    return ThinkingPlan(
        thinking={"type": "enabled", "budget_tokens": budget},
        output_config=output_config,
        max_tokens=min(max(max_tokens, budget + ANSWER_HEADROOM_TOKENS), traits.max_output_tokens),
    )


def plan_thinking(
    reasoning: Union[int, str, None],
    traits: ModelTraits,
    *,
    model: str,
    max_tokens: int,
    return_reasoning: bool,
    max_tokens_capped: bool = False,
) -> ThinkingPlan:
    """
    Builds the thinking fields for one request (none when reasoning is unset).
    ``max_tokens_capped`` says ``max_tokens`` came from the caller and must not grow.
    """
    if reasoning is None:
        # Models that think anyway still need display opted in to return text.
        wants_display = return_reasoning and traits.thinks_by_default and traits.summarized_display_opt_in
        plan = ThinkingPlan(thinking={"type": "adaptive", "display": "summarized"}) if wants_display else ThinkingPlan()
    else:
        value = _normalise(reasoning)
        if value == NO_REASONING:
            plan = _switched_off(traits, model)
        elif traits.thinking == "budget":
            budget = value if isinstance(value, int) else EFFORT_BUDGETS[value]
            plan = _budgeted(budget, None if isinstance(value, int) else value, traits, max_tokens,
                             max_tokens_capped)
        else:
            plan = _adaptive(value if isinstance(value, str) else _effort_for_budget(value), traits, return_reasoning)
    plan.max_tokens = plan.max_tokens or max_tokens
    return plan
