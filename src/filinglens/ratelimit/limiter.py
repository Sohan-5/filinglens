"""Token-bucket rate limiting with in-memory and Redis backends.

A bucket holds up to `burst` tokens and refills at `rate` tokens per second. Each request costs one
token (or `cost`). When the bucket is empty the request is rejected with the time until a token is
available, which the API returns as `Retry-After`.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

import redis.asyncio as aioredis


@dataclass(frozen=True)
class Decision:
    allowed: bool
    remaining: int
    limit: int
    retry_after_s: float  # 0 when allowed
    reset_after_s: float  # seconds until the bucket is full again


class TokenBucket:
    """Thread-safe token bucket. `acquire()` blocks (used for outbound SEC requests)."""

    def __init__(self, rate: float, burst: int, clock=time.monotonic):
        if rate <= 0 or burst <= 0:
            raise ValueError("rate and burst must be positive")
        self.rate, self.burst, self._clock = rate, burst, clock
        self._tokens = float(burst)
        self._ts = clock()
        self._lock = threading.Lock()

    def _refill(self, now: float) -> None:
        self._tokens = min(self.burst, self._tokens + (now - self._ts) * self.rate)
        self._ts = now

    def try_take(self, cost: float = 1.0) -> Decision:
        with self._lock:
            now = self._clock()
            self._refill(now)
            if self._tokens >= cost:
                self._tokens -= cost
                return Decision(True, int(self._tokens), self.burst, 0.0, (self.burst - self._tokens) / self.rate)
            wait = (cost - self._tokens) / self.rate
            return Decision(False, int(self._tokens), self.burst, wait, (self.burst - self._tokens) / self.rate)

    def acquire(self, cost: float = 1.0, sleep=time.sleep) -> None:
        while True:
            d = self.try_take(cost)
            if d.allowed:
                return
            sleep(d.retry_after_s)


class RateLimiter(Protocol):
    async def check(self, key: str, cost: float = 1.0) -> Decision: ...


class MemoryRateLimiter:
    """Per-key buckets in process memory, with LRU eviction so the key space cannot grow unbounded."""

    def __init__(self, per_minute: int, burst: int, max_keys: int = 50_000, clock=time.monotonic):
        self.rate = per_minute / 60.0
        self.burst = burst
        self.max_keys = max_keys
        self._clock = clock
        self._buckets: OrderedDict[str, TokenBucket] = OrderedDict()
        self._lock = threading.Lock()

    async def check(self, key: str, cost: float = 1.0) -> Decision:
        with self._lock:
            b = self._buckets.get(key)
            if b is None:
                b = TokenBucket(self.rate, self.burst, clock=self._clock)
                self._buckets[key] = b
                if len(self._buckets) > self.max_keys:
                    self._buckets.popitem(last=False)
            else:
                self._buckets.move_to_end(key)
        return b.try_take(cost)


# KEYS[1] bucket key; ARGV: rate/s, burst, cost, now (seconds, float)
_LUA = """
local key   = KEYS[1]
local rate  = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local cost  = tonumber(ARGV[3])
local now   = tonumber(ARGV[4])
local state = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil then tokens = burst; ts = now end
if now > ts then tokens = math.min(burst, tokens + (now - ts) * rate) end
ts = math.max(ts, now)
local allowed = 0
local retry = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry = (cost - tokens) / rate
end
redis.call('HSET', key, 'tokens', tokens, 'ts', ts)
redis.call('EXPIRE', key, math.ceil(burst / rate) + 60)
return {allowed, tostring(tokens), tostring(retry)}
"""


class RedisRateLimiter:
    """Distributed token bucket. One atomic Lua call per request; state expires when idle.

    Fails open if Redis is unreachable (logged and counted) so that a cache outage does not take
    the API down; set `fail_open=False` to fail closed instead.
    """

    def __init__(self, url: str, per_minute: int, burst: int, prefix: str = "fl:rl:", fail_open: bool = True,
                 client: aioredis.Redis | None = None):
        self.rate = per_minute / 60.0
        self.burst = burst
        self.prefix = prefix
        self.fail_open = fail_open
        self._r = client or aioredis.from_url(url)
        self._script = self._r.register_script(_LUA)

    async def check(self, key: str, cost: float = 1.0) -> Decision:
        try:
            allowed, tokens, retry = await self._script(
                keys=[self.prefix + key], args=[self.rate, self.burst, cost, time.time()]
            )
        except Exception:  # noqa: BLE001 - any backend failure
            from ..observability import METRICS

            METRICS.ratelimit_backend_errors.inc()
            if self.fail_open:
                return Decision(True, self.burst, self.burst, 0.0, 0.0)
            return Decision(False, 0, self.burst, 1.0, 1.0)
        tokens_f, retry_f = float(tokens), float(retry)
        return Decision(bool(int(allowed)), int(tokens_f), self.burst, retry_f, (self.burst - tokens_f) / self.rate)


def build_rate_limiter(settings) -> RateLimiter:
    if settings.rate_limit_backend == "redis":
        return RedisRateLimiter(settings.redis_url, settings.rate_limit_per_minute, settings.rate_limit_burst)
    return MemoryRateLimiter(settings.rate_limit_per_minute, settings.rate_limit_burst)
