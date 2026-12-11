"""
Bridges normalised Usage onto the cost tracker.
"""

from utils.logging import get_logger
from core.llm_models.cost_tracker import cost_tracker
from core.llm_models.schemas.results import Usage

logger = get_logger("LLMUsage")


def record_usage(module_name: str, model: str, usage: Usage, duration: float) -> None:
    """
    Records one successful call. Cache writes are billed with regular input
    (providers charge them at or slightly above the input rate); cache reads
    use the model's cached-token rate.
    """
    billable_input = usage.input_tokens + usage.cache_write_tokens
    costs = cost_tracker.calculate_cost(model, billable_input, usage.output_tokens, usage.cached_tokens)
    cost_tracker.record_transaction(
        module_name,
        model,
        costs,
        duration,
        input_tokens=billable_input,
        output_tokens=usage.output_tokens,
        cached_tokens=usage.cached_tokens,
    )
    logger.info(
        f"{model}: {billable_input} in / {usage.output_tokens} out / "
        f"{usage.cached_tokens} cached tokens, ${costs['total_cost']:.6f}, {duration:.2f}s"
    )
