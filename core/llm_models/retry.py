"""
Retry with exponential backoff, shared by every provider.

The SDK clients are created with their own retries switched off so that this
is the only retry layer: one policy, one place to reason about how many times
a request can be sent (and billed).
"""

import random
import time
from typing import Callable, TypeVar

from utils.logging import get_logger
from core.llm_models.errors import LLMError

logger = get_logger("LLMRetry")

DEFAULT_MAX_ATTEMPTS: int = 3
BASE_DELAY_SECONDS: float = 1.0
MAX_DELAY_SECONDS: float = 30.0

T = TypeVar("T")


def backoff_delay(attempt: int, retry_after: float | None = None) -> float:
    """
    Seconds to wait before retry number ``attempt`` (1-based).

    A provider's Retry-After wins when present. Otherwise the delay doubles
    each attempt with full jitter, so concurrent callers do not retry in step.
    """
    if retry_after is not None and retry_after > 0:
        return min(retry_after, MAX_DELAY_SECONDS)
    ceiling = min(MAX_DELAY_SECONDS, BASE_DELAY_SECONDS * (2 ** (attempt - 1)))
    return random.uniform(0, ceiling)


def call_with_retry(
    operation: Callable[[], T],
    *,
    translate: Callable[[Exception], LLMError],
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    description: str = "LLM call",
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """
    Runs ``operation`` until it succeeds, a non-retryable error occurs, or the
    attempts run out. Every exception is translated to an LLMError first, so
    only genuinely transient failures (rate limits, timeouts, 5xx) are retried.
    """
    attempts = max(1, max_attempts)

    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as raw_error:
            error = raw_error if isinstance(raw_error, LLMError) else translate(raw_error)
            final_attempt = attempt == attempts

            if not error.retryable or final_attempt:
                if error is raw_error:
                    raise
                raise error from raw_error

            delay = backoff_delay(attempt, error.retry_after)
            logger.warning(
                f"{description} failed on attempt {attempt}/{attempts} "
                f"({type(error).__name__}); retrying in {delay:.1f}s."
            )
            sleep(delay)

    raise AssertionError("unreachable: the loop either returns or raises")
