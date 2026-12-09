import asyncio
import datetime as dt

import fakeredis
import pytest

from filinglens.ratelimit import BudgetExceeded, CostBudget, MemoryRateLimiter, RedisRateLimiter, TokenBucket


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_token_bucket_burst_then_refill():
    c = Clock()
    b = TokenBucket(rate=2.0, burst=3, clock=c)
    assert all(b.try_take().allowed for _ in range(3))
    d = b.try_take()
    assert not d.allowed and d.retry_after_s == pytest.approx(0.5)
    c.t += 0.5
    assert b.try_take().allowed


def test_token_bucket_acquire_sleeps_until_allowed():
    c = Clock()
    b = TokenBucket(rate=10.0, burst=1, clock=c)
    slept = []

    def sleep(s):
        slept.append(s)
        c.t += s

    b.acquire(sleep=sleep)
    b.acquire(sleep=sleep)
    assert slept and sum(slept) == pytest.approx(0.1)


def test_memory_limiter_isolates_keys_and_evicts():
    c = Clock()
    lim = MemoryRateLimiter(per_minute=60, burst=2, max_keys=2, clock=c)

    async def go():
        assert (await lim.check("a")).allowed and (await lim.check("a")).allowed
        assert not (await lim.check("a")).allowed
        assert (await lim.check("b")).allowed
        await lim.check("c")  # evicts "a"
        assert len(lim._buckets) == 2

    asyncio.run(go())


def test_redis_limiter_atomic_lua():
    async def go():
        r = fakeredis.aioredis.FakeRedis()
        lim = RedisRateLimiter("redis://unused", per_minute=60, burst=3, client=r)
        results = await asyncio.gather(*(lim.check("k") for _ in range(5)))
        assert sum(d.allowed for d in results) == 3
        blocked = [d for d in results if not d.allowed][0]
        assert blocked.retry_after_s > 0

    asyncio.run(go())


def test_redis_limiter_fails_open_when_backend_down():
    class Broken:
        def register_script(self, _):
            async def boom(**kw):
                raise ConnectionError("down")
            return boom

    lim = RedisRateLimiter("redis://unused", 60, 3, client=Broken())
    assert asyncio.run(lim.check("k")).allowed
    lim_closed = RedisRateLimiter("redis://unused", 60, 3, client=Broken(), fail_open=False)
    assert not asyncio.run(lim_closed.check("k")).allowed


def test_budget_zero_refuses_paid_calls_and_resets_daily():
    day = [dt.date(2026, 1, 1)]
    b = CostBudget(0.0, today=lambda: day[0])
    b.reserve(0.0)  # free calls are fine
    with pytest.raises(BudgetExceeded):
        b.reserve(0.001)
    b2 = CostBudget(0.01, today=lambda: day[0])
    b2.reserve(0.005)
    b2.record(0.009)
    with pytest.raises(BudgetExceeded):
        b2.reserve(0.005)
    day[0] = dt.date(2026, 1, 2)
    b2.reserve(0.005)
