"""The turn gate: one in-flight turn per session.

Both backends are tested with the same assertions, so the in-process fallback
can't silently diverge from the redis one.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import anyio
import pytest

from lantern.turns import TurnBusy, TurnGate


@pytest.fixture(params=["redis", "memory"])
def backend(request) -> tuple[str, str]:
    """(url, expected backend). The redis case skips when redis is down."""
    if request.param == "redis":
        return request.getfixturevalue("redis_url"), "redis"
    return "", "memory"


@pytest.fixture
async def gate(backend):
    url, _ = backend
    gate = await TurnGate.create(url, 30)
    yield gate
    await gate.aclose()


def session_id() -> str:
    """Unique per test, so leftovers in a shared redis can't make a test pass or fail."""
    return f"test-{uuid4().hex}"


async def test_backend_is_the_one_we_asked_for(gate, backend):
    assert gate.backend == backend[1]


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
