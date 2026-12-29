"""Tests for exponential backoff retry policy with jitter."""

from __future__ import annotations

import random

import pytest

from agent_kernel.protocol.errors import AuthenticationError, ProviderError, RateLimitError
from agent_kernel.protocol.retry import RetryPolicy, retry_async


def test_retry_policy_validation_and_delay_bounds() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(base_delay=-0.1)
    with pytest.raises(ValueError):
        RetryPolicy(max_delay=-1.0)
    with pytest.raises(ValueError):
        RetryPolicy(jitter_ratio=1.5)

    policy = RetryPolicy(max_attempts=4, base_delay=0.1, max_delay=0.25, jitter_ratio=0.2)
    rng = random.Random(42)

    d1 = policy.compute_delay(1, rng=rng)
    assert 0.08 <= d1 <= 0.12

    d2 = policy.compute_delay(2, rng=rng)
    assert 0.16 <= d2 <= 0.24

    d3 = policy.compute_delay(3, rng=rng)
    assert 0.0 <= d3 <= 0.25

    assert policy.compute_delay(1, retry_after=1.75, rng=rng) == 1.75

    det_policy = RetryPolicy(max_attempts=4, base_delay=0.1, max_delay=0.25, jitter_ratio=0.0)
    assert det_policy.compute_delay(1, retry_after=float("inf")) == 0.1
    assert det_policy.compute_delay(1, retry_after=float("-inf")) == 0.1
    assert det_policy.compute_delay(1, retry_after=float("nan")) == 0.1


async def test_retry_async_succeeds_without_sleeping_on_first_attempt() -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def ok() -> str:
        return "done"

    result = await retry_async(ok, RetryPolicy(max_attempts=3), sleep_fn=fake_sleep)
    assert result == "done"
    assert sleeps == []


async def test_retry_async_retries_retryable_errors_and_honors_retry_after() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RateLimitError("slow down", retry_after=1.25)
        if attempts == 2:
            raise ProviderError("temporary 503", status_code=503, retryable=True)
        return "recovered"

    policy = RetryPolicy(max_attempts=3, base_delay=0.1, max_delay=2.0, jitter_ratio=0.0)
    result = await retry_async(flaky, policy, sleep_fn=fake_sleep)
    assert result == "recovered"
    assert attempts == 3
    assert sleeps == [1.25, 0.2]


async def test_retry_async_fails_immediately_on_authentication_error() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def unauthorized() -> str:
        nonlocal attempts
        attempts += 1
        raise AuthenticationError("invalid token")

    with pytest.raises(AuthenticationError):
        await retry_async(unauthorized, RetryPolicy(max_attempts=4), sleep_fn=fake_sleep)

    assert attempts == 1
    assert sleeps == []


async def test_retry_async_exhausts_max_attempts_and_reraises() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def always_500() -> str:
        nonlocal attempts
        attempts += 1
        raise ProviderError("internal error", status_code=500, retryable=True)

    policy = RetryPolicy(max_attempts=3, base_delay=0.05, max_delay=1.0, jitter_ratio=0.0)
    with pytest.raises(ProviderError) as exc_info:
        await retry_async(always_500, policy, sleep_fn=fake_sleep)

    assert exc_info.value.status_code == 500
    assert attempts == 3
    assert len(sleeps) == 2


async def test_retry_async_does_not_retry_unexpected_non_kernel_errors() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def boom() -> str:
        nonlocal attempts
        attempts += 1
        raise ValueError("bug in caller")

    with pytest.raises(ValueError, match="bug in caller"):
        await retry_async(boom, RetryPolicy(max_attempts=3), sleep_fn=fake_sleep)

    assert attempts == 1
    assert sleeps == []
