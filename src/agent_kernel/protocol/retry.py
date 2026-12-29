"""Exponential backoff retry policy with jitter for async operations."""

from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from agent_kernel.protocol.errors import KernelError, RateLimitError

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    """Configuration for bounded exponential backoff retries."""

    max_attempts: int = 3
    base_delay: float = 0.05
    max_delay: float = 2.0
    jitter_ratio: float = 0.2

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay < 0.0:
            raise ValueError("base_delay must be >= 0.0")
        if self.max_delay < 0.0:
            raise ValueError("max_delay must be >= 0.0")
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise ValueError("jitter_ratio must be between 0.0 and 1.0")

    def compute_delay(
        self,
        attempt: int,
        retry_after: float | None = None,
        rng: random.Random | None = None,
    ) -> float:
        """Compute delay in seconds after a failed 1-based attempt."""
        if retry_after is not None and math.isfinite(retry_after) and retry_after >= 0.0:
            return float(retry_after)

        exponent = max(0, attempt - 1)
        raw_delay = min(self.max_delay, self.base_delay * (2**exponent))
        if self.jitter_ratio == 0.0 or raw_delay == 0.0:
            return raw_delay

        rand = rng if rng is not None else random
        jitter_factor = 1.0 + rand.uniform(-self.jitter_ratio, self.jitter_ratio)
        return max(0.0, min(self.max_delay, raw_delay * jitter_factor))


def is_retryable(exc: Exception) -> bool:
    """Return True if exc is a retryable KernelError."""
    return isinstance(exc, KernelError) and exc.retryable


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Execute an async callable with exponential backoff retries on retryable KernelErrors."""
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await fn()
        except KernelError as exc:
            if not exc.retryable or attempt >= policy.max_attempts:
                raise
            retry_after = exc.retry_after if isinstance(exc, RateLimitError) else None
            delay = policy.compute_delay(attempt, retry_after=retry_after)
            await sleep_fn(delay)

    raise AssertionError("retry_async loop exited unexpectedly")
