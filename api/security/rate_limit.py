"""
In-memory token-bucket rate limiting, one bucket per API key (or client IP).

The state lives in this process only: with several workers or replicas each
one enforces the limit separately, so the effective limit is multiplied.
Deployments that scale out need a shared store (Redis, the API gateway) instead.
"""

import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

SECONDS_PER_MINUTE: float = 60.0


@dataclass
class _Bucket:
    tokens: float
    updated: float


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    retry_after: int = 0


class RateLimiter:
    """
    Thread-safe: FastAPI runs ``def`` endpoints and dependencies in a thread
    pool. Memory is bounded by ``max_clients``; the least recently seen
    buckets are evicted first, and any bucket idle long enough to have
    refilled completely is dropped since it is indistinguishable from a new one.
    """

    def __init__(self, per_minute: int, max_clients: int, clock: Callable[[], float] = time.monotonic):
        self.capacity = float(per_minute)
        self.refill_per_second = per_minute / SECONDS_PER_MINUTE
        self.max_clients = max_clients
        self._clock = clock
        self._buckets: "OrderedDict[str, _Bucket]" = OrderedDict()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.capacity > 0

    def check(self, key: str) -> RateDecision:
        if not self.enabled:
            return RateDecision(True)
        now = self._clock()
        with self._lock:
            bucket = self._take_bucket(key, now)
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return RateDecision(True)
            wait = (1.0 - bucket.tokens) / self.refill_per_second
            return RateDecision(False, max(1, math.ceil(wait)))

    def __len__(self) -> int:
        return len(self._buckets)

    def _take_bucket(self, key: str, now: float) -> _Bucket:
        bucket = self._buckets.get(key)
        if bucket is None:
            self._evict(now)
            bucket = _Bucket(tokens=self.capacity, updated=now)
            self._buckets[key] = bucket
        else:
            elapsed = max(0.0, now - bucket.updated)
            bucket.tokens = min(self.capacity, bucket.tokens + elapsed * self.refill_per_second)
            bucket.updated = now
            self._buckets.move_to_end(key)
        return bucket

    def _evict(self, now: float) -> None:
        """Drops fully refilled buckets from the idle end, then the oldest ones if still full."""
        full_after = self.capacity / self.refill_per_second
        while self._buckets:
            oldest_key, oldest = next(iter(self._buckets.items()))
            if now - oldest.updated < full_after:
                break
            del self._buckets[oldest_key]
        while len(self._buckets) >= self.max_clients:
            self._buckets.popitem(last=False)
