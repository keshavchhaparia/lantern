"""Per-user ceilings on turns and spend.

Mostly the in-process backend, which is what a single worker uses. The redis
path shares the same logic through the same interface; a couple of tests at the
end pin what differs, which is where the counter lives.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from types import SimpleNamespace

from lantern.limits import Limits, RateLimited, UserLimiter, key_for


def limiter(turns: int = 3, usd: float = 0.0, window: int = 60) -> UserLimiter:
    return UserLimiter(window_seconds=window, turn_limit=turns, cost_limit_usd=usd)


# ── the counters ─────────────────────────────────────────────────────────────


async def test_turns_are_allowed_up_to_the_limit():
    gate = limiter(turns=3)
    for _ in range(3):
        await gate.check_and_count("user:a")

    with pytest.raises(RateLimited) as caught:
        await gate.check_and_count("user:a")
    assert caught.value.what == "turn"
    assert caught.value.retry_after == 60


async def test_one_user_hitting_a_limit_does_not_block_another():
    """The whole point of keying it: a shared bucket would let one busy client
    lock out everybody else."""
    gate = limiter(turns=2)
    for _ in range(2):
        await gate.check_and_count("user:noisy")
    with pytest.raises(RateLimited):
        await gate.check_and_count("user:noisy")

    await gate.check_and_count("user:quiet")  # unaffected


async def test_the_window_rolls():
    gate = limiter(turns=1, window=1)
    await gate.check_and_count("user:a")
    with pytest.raises(RateLimited):
        await gate.check_and_count("user:a")

    await asyncio.sleep(1.1)
    await gate.check_and_count("user:a")  # a new window


async def test_the_window_is_not_pushed_forward_by_traffic():
    """A window that resets its expiry on every turn never closes under
    sustained load, and the limit becomes a lifetime total rather than a rate."""
    gate = limiter(turns=100, window=1)
    for _ in range(5):
        await gate.check_and_count("user:a")
        await asyncio.sleep(0.3)

    # 1.5s of traffic through a 1s window: the first window must have expired
    # despite a turn arriving every 300ms.
    assert await gate._peek("lantern:turns:user:a") < 5


# ── spend ────────────────────────────────────────────────────────────────────


async def test_spend_is_counted_from_real_cost():
    gate = limiter(turns=0, usd=1.0)
    await gate.check_and_count("user:a")
    await gate.record_cost("user:a", 0.6)
    await gate.check_and_count("user:a")  # 0.6 < 1.0, still fine
    await gate.record_cost("user:a", 0.6)

    with pytest.raises(RateLimited) as caught:
        await gate.check_and_count("user:a")
    assert caught.value.what == "spend"


async def test_spend_overshoots_by_at_most_one_turn():
    """A turn's cost is unknowable until it has run, so the turn that crosses
    the line completes and the next is refused."""
    gate = limiter(turns=0, usd=0.10)
    await gate.check_and_count("user:a")
    await gate.record_cost("user:a", 99.0)  # one wildly expensive turn

    with pytest.raises(RateLimited):
        await gate.check_and_count("user:a")


async def test_the_two_counters_are_independent():
    """A cheap flood is caught by turns; one expensive turn by spend."""
    cheap = limiter(turns=2, usd=1000.0)
    for _ in range(2):
        await cheap.check_and_count("user:a")
        await cheap.record_cost("user:a", 0.00001)
    with pytest.raises(RateLimited) as caught:
        await cheap.check_and_count("user:a")
    assert caught.value.what == "turn"

    dear = limiter(turns=1000, usd=0.01)
    await dear.check_and_count("user:b")
    await dear.record_cost("user:b", 5.0)
    with pytest.raises(RateLimited) as caught:
        await dear.check_and_count("user:b")
    assert caught.value.what == "spend"


# ── switches and keys ────────────────────────────────────────────────────────


async def test_zero_disables_everything():
    gate = limiter(turns=0, usd=0.0)
    assert not gate.enabled
    for _ in range(500):
        await gate.check_and_count("user:a")


async def test_spend_is_not_recorded_when_its_limit_is_off():
    """No point paying for the write when nothing reads it."""
    gate = limiter(turns=5, usd=0.0)
    await gate.record_cost("user:a", 10.0)
    assert await gate._peek("lantern:spend:user:a") == 0.0


def test_a_user_is_keyed_by_user_and_a_stranger_by_session():
    assert key_for("alice", "sess1") == "user:alice"
    # Not one shared anonymous bucket, where the first busy client would lock
    # out every other anonymous caller.
    assert key_for(None, "sess1") == "session:sess1"
    assert key_for(None, "sess2") != key_for(None, "sess1")


async def test_recording_cost_never_raises():
    """A turn that committed must not fail on bookkeeping."""

    class Broken(UserLimiter):
        async def _bump_by(self, key, amount):
            raise RuntimeError("counter is on fire")

    gate = Broken(window_seconds=60, turn_limit=0, cost_limit_usd=1.0)
    await gate.record_cost("user:a", 0.5)  # logged, not raised


# ── the redis backend ────────────────────────────────────────────────────────


@pytest.fixture
async def redis_client(redis_url):
    from redis.asyncio import Redis

    client = Redis.from_url(redis_url, decode_responses=True)
    yield client
    await client.aclose()


async def test_redis_counters_use_the_lantern_prefix(redis_client):
    """Lantern can share a redis with other services; its counters must not collide."""
    key = f"user:test-{uuid4().hex}"
    gate = UserLimiter(60, turn_limit=2, cost_limit_usd=1.0, redis_client=redis_client)
    assert gate.backend == "redis"
    try:
        await gate.check_and_count(key)
        await gate.record_cost(key, 0.25)

        assert float(await redis_client.get(f"lantern:turns:{key}")) == 1.0
        assert float(await redis_client.get(f"lantern:spend:{key}")) == 0.25
        # The window rolls from the first event, so the counter must expire.
        assert 0 < await redis_client.ttl(f"lantern:turns:{key}") <= 60
    finally:
        await redis_client.delete(f"lantern:turns:{key}", f"lantern:spend:{key}")


async def test_redis_turn_limit_is_enforced(redis_client):
    key = f"user:test-{uuid4().hex}"
    gate = UserLimiter(60, turn_limit=2, cost_limit_usd=0.0, redis_client=redis_client)
    try:
        for _ in range(2):
            await gate.check_and_count(key)
        with pytest.raises(RateLimited):
            await gate.check_and_count(key)
    finally:
        await redis_client.delete(f"lantern:turns:{key}")


async def test_an_unreachable_redis_fails_open():
    """Refusing every turn because a counter is unreachable would turn a spend
    guard into an outage."""
    from redis.asyncio import Redis

    dead = Redis.from_url("redis://127.0.0.1:6390/0", socket_connect_timeout=0.2)
    gate = UserLimiter(60, turn_limit=1, cost_limit_usd=0.01, redis_client=dead)
    try:
        for _ in range(3):
            await gate.check_and_count("user:a")  # never raises
        await gate.record_cost("user:a", 5.0)
    finally:
        await dead.aclose()


# ── Limits: the minute, daily and global ceilings together ──────────────────


def _limits(**overrides) -> Limits:
    values = dict(user_limit_window_seconds=60, user_turn_limit=0, user_cost_limit_usd=0,
                  user_daily_turn_limit=0, user_daily_cost_limit_usd=0, global_daily_cost_limit_usd=0)
    values.update(overrides)
    return Limits.create(SimpleNamespace(**values))


async def test_the_daily_turn_limit_holds_when_the_minute_one_is_off():
    limits = _limits(user_daily_turn_limit=2)
    await limits.check_and_count("user:alice")
    await limits.check_and_count("user:alice")
    with pytest.raises(RateLimited) as caught:
        await limits.check_and_count("user:alice")
    assert caught.value.what == "turn" and caught.value.retry_after == Limits.DAY


async def test_the_daily_spend_limit_is_per_user():
    limits = _limits(user_daily_cost_limit_usd=1.0)
    await limits.record_cost("user:alice", 1.5)
    with pytest.raises(RateLimited):
        await limits.check_and_count("user:alice")
    await limits.check_and_count("user:bob")   # bob has spent nothing


async def test_the_global_spend_limit_stops_everyone():
    """The key's total: once everyone together is over it, nobody gets a turn."""
    limits = _limits(global_daily_cost_limit_usd=1.0)
    await limits.record_cost("user:alice", 0.6)
    await limits.record_cost("user:bob", 0.6)
    for user in ("user:alice", "user:bob", "user:carol"):
        with pytest.raises(RateLimited):
            await limits.check_and_count(user)


async def test_windows_count_apart():
    """A minute's turns must not land in the day's counter under the same key."""
    limits = _limits(user_turn_limit=1, user_daily_turn_limit=5)
    await limits.check_and_count("user:alice")
    with pytest.raises(RateLimited) as caught:
        await limits.check_and_count("user:alice")
    assert caught.value.retry_after == 60



# ── Mongo backend: no redis, counters shared by every process ───────────────


@pytest.fixture
def counters(mongo, db_name):
    return mongo[db_name][f"limits_{uuid4().hex[:8]}"]


async def test_mongo_counters_enforce_the_turn_limit_across_limiters(counters):
    """Two processes (two limiters) on one collection count the same turns."""
    one = UserLimiter(60, turn_limit=2, cost_limit_usd=0, mongo_collection=counters)
    two = UserLimiter(60, turn_limit=2, cost_limit_usd=0, mongo_collection=counters)
    assert one.backend == "mongo"
    await one.check_and_count("user:a")
    await two.check_and_count("user:a")
    with pytest.raises(RateLimited):
        await one.check_and_count("user:a")


async def test_mongo_counters_enforce_spend(counters):
    gate = UserLimiter(60, turn_limit=0, cost_limit_usd=1.0, mongo_collection=counters)
    await gate.record_cost("user:a", 0.6)
    await gate.check_and_count("user:a")
    await gate.record_cost("user:a", 0.6)
    with pytest.raises(RateLimited):
        await gate.check_and_count("user:a")
    assert await gate._peek("lantern:spend:user:a") == pytest.approx(1.2)


async def test_a_closed_mongo_window_starts_again(counters):
    """The window rolls from its first event: once it has closed, the count restarts."""
    gate = UserLimiter(1, turn_limit=1, cost_limit_usd=0, mongo_collection=counters)
    await gate.check_and_count("user:a")
    with pytest.raises(RateLimited):
        await gate.check_and_count("user:a")
    await asyncio.sleep(1.2)
    await gate.check_and_count("user:a")
    assert counters.find_one({"_id": "lantern:turns:user:a"})["value"] == 1


async def test_later_events_do_not_extend_a_mongo_window(counters):
    gate = UserLimiter(60, turn_limit=0, cost_limit_usd=10, mongo_collection=counters)
    await gate.record_cost("user:a", 1)
    first = counters.find_one({"_id": "lantern:spend:user:a"})["expires_at"]
    await asyncio.sleep(0.05)
    await gate.record_cost("user:a", 1)
    assert counters.find_one({"_id": "lantern:spend:user:a"})["expires_at"] == first


async def test_unreachable_mongo_counters_fail_open():
    """A spend guard that cannot count must not become an outage."""
    from pymongo import MongoClient

    dead = MongoClient("mongodb://127.0.0.1:27999", serverSelectionTimeoutMS=200)["x"]["limits"]
    gate = UserLimiter(60, turn_limit=1, cost_limit_usd=0.01, mongo_collection=dead)
    for _ in range(3):
        await gate.check_and_count("user:a")


async def test_limits_use_mongo_without_redis(counters):
    limits = Limits.create(SimpleNamespace(user_limit_window_seconds=60, user_turn_limit=1, user_cost_limit_usd=0,
                                           user_daily_turn_limit=0, user_daily_cost_limit_usd=0,
                                           global_daily_cost_limit_usd=0), mongo_collection=counters)
    assert limits.backend == "mongo"
    await limits.check_and_count("user:a")
    with pytest.raises(RateLimited):
        await limits.check_and_count("user:a")
