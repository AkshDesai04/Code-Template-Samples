"""
Offline tests for Anthropic request limits and account errors: a caller's
max_tokens is never raised by a thinking budget, billing failures are
permission errors, and video is declared because it is sampled into frames.
"""

import pytest

from core.llm_models.capabilities import Capability
from core.llm_models.errors import PermissionDeniedError
from core.llm_models.providers.anthropic.model_traits import traits_for
from core.llm_models.providers.anthropic.thinking import MIN_BUDGET_TOKENS, plan_thinking
from test_provider_anthropic_support import APIStatusError, build, client, fake_sdk, provider  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]


@pytest.mark.parametrize("model, reasoning", [
    ("claude-haiku-4-5", {"reasoning_effort": "high"}),
    ("claude-haiku-4-5", {"reasoning_budget": 1_000_000}),
    ("claude-opus-4-5", {"reasoning_effort": "max"}),
])
def test_caller_max_tokens_is_a_hard_cap(model, reasoning):
    kwargs = build(model=model, max_tokens=4096, **reasoning)
    assert kwargs["max_tokens"] == 4096
    budget = kwargs["thinking"]["budget_tokens"]
    assert MIN_BUDGET_TOKENS <= budget < 4096


def test_thinking_is_dropped_when_no_budget_fits_under_the_cap():
    kwargs = build(model="claude-haiku-4-5", max_tokens=1500, reasoning_effort="high")
    assert kwargs["max_tokens"] == 1500 and "thinking" not in kwargs


def test_a_small_budget_under_a_large_cap_is_kept():
    kwargs = build(model="claude-haiku-4-5", max_tokens=32_000, reasoning_budget=2048)
    assert kwargs["max_tokens"] == 32_000 and kwargs["thinking"]["budget_tokens"] == 2048


def test_without_caller_max_tokens_the_planner_may_raise_its_default():
    kwargs = build(model="claude-haiku-4-5", reasoning_budget=1_000_000)
    assert kwargs["max_tokens"] == 64_000
    assert kwargs["thinking"]["budget_tokens"] == 64_000 - 4096


def test_plan_thinking_defaults_to_uncapped_for_direct_callers():
    plan = plan_thinking("high", traits_for("claude-haiku-4-5"), model="claude-haiku-4-5",
                         max_tokens=4096, return_reasoning=False)
    assert plan.max_tokens == 8192 + 4096


@pytest.mark.parametrize("error", [
    APIStatusError(status_code=402, type="billing_error"),
    APIStatusError(status_code=200, type="billing_error"),     # raised mid-stream
])
def test_billing_errors_are_permission_errors(provider, error):
    translated = provider.translate_error(error)
    assert type(translated) is PermissionDeniedError and not translated.retryable


def test_video_input_is_declared(provider):
    assert provider.supports(Capability.VIDEO_INPUT)
    assert not provider.supports(Capability.AUDIO_INPUT)
