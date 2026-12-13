"""The turn gate: one in-flight turn per session.

All three backends are tested with the same assertions, so neither the Mongo
one nor the in-process fallback can silently diverge from the redis one.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import anyio
import pytest

from lantern.turns import TurnBusy, TurnGate


@pytest.fixture(params=["redis", "mongo", "memory"])
def backend(request) -> tuple[str, object, str]:
    """(redis url, mongo collection, expected backend). The redis case skips when redis is down."""
    if request.param == "redis":
        return request.getfixturevalue("redis_url"), None, "redis"
    if request.param == "mongo":
        return "", request.getfixturevalue("locks"), "mongo"
    return "", None, "memory"


@pytest.fixture
def locks(mongo, db_name):
    return mongo[db_name][f"turn_locks_{uuid4().hex[:8]}"]


@pytest.fixture
async def gate(backend):
    url, collection, _ = backend
    gate = await TurnGate.create(url, 30, collection)
    yield gate
    await gate.aclose()


def session_id() -> str:
    """Unique per test, so leftovers in a shared redis can't make a test pass or fail."""
    return f"test-{uuid4().hex}"


async def test_backend_is_the_one_we_asked_for(gate, backend):
    assert gate.backend == backend[2]


async def test_second_turn_on_a_held_session_is_rejected(gate):
    sid = session_id()
    async with gate.hold(sid):
        with pytest.raises(TurnBusy):
            async with gate.hold(sid):
                pass


async def test_lock_is_released_afterwards(gate):
    sid = session_id()
    async with gate.hold(sid):
        pass
    async with gate.hold(sid):  # must not raise
        pass


async def test_lock_is_released_even_if_the_turn_raises(gate):
    sid = session_id()
    with pytest.raises(ValueError):
        async with gate.hold(sid):
            raise ValueError("turn blew up")
    async with gate.hold(sid):  # not wedged
        pass


async def test_different_sessions_do_not_block_each_other(gate):
    async with gate.hold(session_id()):
        async with gate.hold(session_id()):  # must not raise
            pass


async def test_exactly_one_of_many_concurrent_turns_wins(gate):
    """Ten simultaneous turns on one session: one proceeds, nine are told no."""
    sid = session_id()

    async def attempt() -> bool:
        try:
            async with gate.hold(sid):
                await asyncio.sleep(0.05)
            return True
        except TurnBusy:
            return False

    outcomes = await asyncio.gather(*(attempt() for _ in range(10)))
    assert sum(outcomes) == 1, outcomes


async def test_lock_survives_anyio_cancellation(gate):
    """An SSE client disconnecting cancels the response task group. anyio's
    cancellation is level-triggered, so an unshielded release in a finally
    block is itself cancelled and the lock survives to its TTL."""
    sid = session_id()

    async def holder() -> None:
        async with gate.hold(sid):
            await anyio.sleep(30)  # still "working" when the client vanishes

    with anyio.move_on_after(0.2):
        await holder()

    async with gate.hold(sid):  # raises TurnBusy if the release was eaten
        pass


async def test_unreachable_redis_falls_back_instead_of_failing():
    """A degraded lock beats refusing to serve."""
    gate = await TurnGate.create("redis://127.0.0.1:6390/0", 30)  # nothing there
    assert gate.backend == "memory"
    await gate.aclose()


async def test_redis_key_uses_the_lantern_prefix(redis_url):
    """Lantern can share a redis with other services; its locks must not collide."""
    gate = await TurnGate.create(redis_url, 30)
    sid = session_id()
    try:
        async with gate.hold(sid):
            assert await gate.redis.exists(f"lantern:turn:{sid}") == 1
        assert await gate.redis.exists(f"lantern:turn:{sid}") == 0
    finally:
        await gate.aclose()


async def test_keepalive_extends_a_turn_beyond_its_ttl(redis_url):
    """A turn longer than the TTL must not lose its lock mid-write, or a second
    turn is admitted and the two race on the same checkpoint."""
    gate = await TurnGate.create(redis_url, 2)
    sid = session_id()
    try:
        async with gate.hold(sid):
            await asyncio.sleep(5)  # 2.5x the TTL
            with pytest.raises(TurnBusy):
                async with gate.hold(sid):
                    pass
    finally:
        await gate.aclose()


# ── Mongo backend: no redis, still correct across processes ─────────────────


async def test_mongo_is_used_when_redis_is_not_configured(locks):
    gate = await TurnGate.create("", 30, locks)
    assert gate.backend == "mongo" and gate.redis is None


async def test_mongo_is_the_fallback_when_redis_is_unreachable(locks):
    gate = await TurnGate.create("redis://127.0.0.1:6390/0", 30, locks)  # nothing there
    assert gate.backend == "mongo"


async def test_two_gates_on_one_collection_exclude_each_other(locks):
    """Two processes (two gates) sharing the database: the second is refused."""
    first, second = await TurnGate.create("", 30, locks), await TurnGate.create("", 30, locks)
    sid = session_id()
    async with first.hold(sid):
        with pytest.raises(TurnBusy):
            async with second.hold(sid):
                pass
    async with second.hold(sid):   # released, so the other process can take it
        pass


async def test_mongo_lock_document_is_removed_after_release(locks):
    gate = await TurnGate.create("", 30, locks)
    sid = session_id()
    async with gate.hold(sid):
        assert locks.count_documents({"_id": f"lantern:turn:{sid}"}) == 1
    assert locks.count_documents({"_id": f"lantern:turn:{sid}"}) == 0


async def test_an_expired_mongo_lock_can_be_taken_over(locks):
    """A process that died mid-turn leaves its lock behind; after the TTL it must not block the session."""
    from datetime import datetime, timedelta, timezone

    sid = session_id()
    locks.insert_one({"_id": f"lantern:turn:{sid}", "token": "dead-process",
                      "expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)})
    gate = await TurnGate.create("", 30, locks)
    async with gate.hold(sid):
        assert locks.find_one({"_id": f"lantern:turn:{sid}"})["token"] != "dead-process"


async def test_mongo_release_never_deletes_someone_elses_lock(locks):
    """If our lock expired and another process took it, our release must leave theirs alone."""
    gate = await TurnGate.create("", 30, locks)
    sid = session_id()
    key = f"lantern:turn:{sid}"
    async with gate.hold(sid):
        locks.update_one({"_id": key}, {"$set": {"token": "someone-else"}})
    assert locks.find_one({"_id": key})["token"] == "someone-else"


async def test_mongo_keepalive_extends_a_turn_beyond_its_ttl(locks):
    gate = await TurnGate.create("", 2, locks)
    sid = session_id()
    async with gate.hold(sid):
        await asyncio.sleep(5)  # 2.5x the TTL
        with pytest.raises(TurnBusy):
            async with gate.hold(sid):
                pass
