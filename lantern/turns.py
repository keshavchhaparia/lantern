"""Turn management: one in-flight turn per session.

This is the piece LangGraph does *not* give you. Two concurrent requests on the
same thread_id both load the same checkpoint and then race to write it, so the
loser's turn silently vanishes from the history. So we gate on the session:
a second turn arriving while one is in flight is rejected (409), rather than
queued or allowed to interleave.

Two backends, same interface:
  * redis  — correct across processes/replicas. Used when REDIS_URL is set.
  * memory — correct for a single process only. The fallback.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator
from uuid import uuid4

import anyio

log = logging.getLogger("lantern.turns")


class TurnBusy(RuntimeError):
    """Raised when a session already has a turn in flight."""


class LockUnavailable(RuntimeError):
    """The lock backend is unreachable, so we can't safely admit a turn."""


# Release only if we still hold it — a lock that expired mid-turn may since have
# been taken by someone else, and deleting it blindly would evict their turn.
_RELEASE_LUA = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('del', KEYS[1])
end
return 0
"""

# Same ownership check, but extends instead of deleting — so a long turn keeps
# its lock without ever being able to extend somebody else's.
_EXTEND_LUA = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('expire', KEYS[1], ARGV[2])
end
return 0
"""

_RELEASE_TIMEOUT_SECONDS = 2.0


class TurnGate:
    def __init__(self, ttl_seconds: int, redis_client=None) -> None:
        self._ttl = ttl_seconds
        self._redis = redis_client
        self._held: set[str] = set()
        self._guard = asyncio.Lock()
        self._release_timeout = _RELEASE_TIMEOUT_SECONDS
        self._release = (
            redis_client.register_script(_RELEASE_LUA) if redis_client else None
        )
        self._extend = (
            redis_client.register_script(_EXTEND_LUA) if redis_client else None
        )

    async def _keepalive(self, key: str, token: str) -> None:
        """Re-extend the lock for as long as the turn is actually running.

        Without this the TTL is a hard cap on turn duration: a turn that outlives
        it loses the lock while still writing, a second turn is admitted, and the
        two race to write the same checkpoint — the precise corruption the gate
        exists to prevent. With it, the TTL only bounds recovery after a crash.
        """
        interval = max(1.0, self._ttl / 3)
        while True:
            await asyncio.sleep(interval)
            if not await self._extend(keys=[key], args=[token, self._ttl]):
                return  # no longer ours; nothing to keep alive

    @classmethod
    async def create(cls, redis_url: str, ttl_seconds: int) -> "TurnGate":
        """Build a gate, preferring redis. Falls back to in-process on any
        connection failure — a degraded lock beats refusing to serve."""
        if not redis_url:
            log.warning(
                "REDIS_URL is not set — the turn lock is in-process, which is "
                "only correct with a single worker. Concurrent turns on one "
                "session will race across workers."
            )
            return cls(ttl_seconds)
        try:
            from redis.asyncio import Redis

            client = Redis.from_url(redis_url, decode_responses=True)
            await client.ping()
            return cls(ttl_seconds, redis_client=client)
        except Exception as exc:
            # Log loudly: this silently downgrades a cross-process guarantee to
            # a per-process one, and it caught typo'd URLs and bad passwords
            # indistinguishably from a transient blip.
            log.warning(
                "cannot reach redis at %s (%s: %s) — falling back to an "
                "in-process turn lock, correct for one worker only",
                redis_url,
                type(exc).__name__,
                exc,
            )
            return cls(ttl_seconds)

    @property
    def backend(self) -> str:
        return "redis" if self._redis else "memory"

    @property
    def redis(self):
        """The connection, or None when this gate fell back to in-process.

        Exposed so the rate limiter can share it: same process, same server,
        and a second connection pool would buy nothing. It also means the two
        degrade together — if the lock is in-process because redis was
        unreachable at boot, the limiter is per-process for the same reason,
        rather than one silently working and the other not.
        """
        return self._redis

    async def healthy(self) -> bool:
        """Probe the backend now, rather than reporting the boot-time choice."""
        if self._redis is None:
            return True  # in-process: nothing to be unreachable
        try:
            await self._redis.ping()
            return True
        except Exception as exc:
            log.warning("redis health probe failed: %s: %s", type(exc).__name__, exc)
            return False

    @asynccontextmanager
    async def hold(self, session_id: str) -> AsyncIterator[None]:
        """Hold the turn for `session_id`, or raise TurnBusy immediately."""
        key = f"lantern:turn:{session_id}"
        if self._redis is not None:
            token = uuid4().hex
            try:
                acquired = await self._redis.set(key, token, nx=True, ex=self._ttl)
            except Exception as exc:
                # Redis went away after boot. Admitting the turn unguarded could
                # corrupt a checkpoint, so refuse — but as a distinct error the
                # API can turn into a 503, not the 500 an unhandled one produced.
                log.error(
                    "turn lock unavailable for %s: %s: %s",
                    session_id,
                    type(exc).__name__,
                    exc,
                )
                raise LockUnavailable(session_id) from exc
            if not acquired:
                raise TurnBusy(session_id)
            keeper = asyncio.create_task(self._keepalive(key, token))
            try:
                yield
            finally:
                keeper.cancel()
                # The release must survive cancellation. When an SSE client
                # disconnects, the response task group is cancelled and anyio's
                # cancellation is level-triggered — it re-fires on every await,
                # so a bare `await release()` here is itself cancelled and the
                # lock survives to its TTL, 409-ing that session for minutes.
                # Shielding lets the DEL through; the timeout stops a wedged
                # redis from hanging teardown.
                with anyio.CancelScope(shield=True):
                    with anyio.move_on_after(self._release_timeout):
                        try:
                            await self._release(keys=[key], args=[token])
                        except Exception as exc:
                            # The lock will expire on its TTL; don't mask the
                            # turn's own outcome with a teardown failure.
                            log.warning(
                                "could not release turn lock for %s (%s) — it "
                                "will expire in up to %ss",
                                session_id,
                                type(exc).__name__,
                                self._ttl,
                            )
        else:
            async with self._guard:
                if key in self._held:
                    raise TurnBusy(session_id)
                self._held.add(key)
            try:
                yield
            finally:
                async with self._guard:
                    self._held.discard(key)

    async def aclose(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
