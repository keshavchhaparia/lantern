"""Turn management: one in-flight turn per session.

This is the piece LangGraph does *not* give you. Two concurrent requests on the
same thread_id both load the same checkpoint and then race to write it, so the
loser's turn silently vanishes from the history. So we gate on the session:
a second turn arriving while one is in flight is rejected (409), rather than
queued or allowed to interleave.

Three backends, same interface:
  * redis  — correct across processes/replicas. Used when REDIS_URL is set.
  * mongo  — also correct across processes/replicas, using the database Lantern
             needs anyway. Used when REDIS_URL is not set (or not reachable).
  * memory — correct for a single process only. Used only when neither is given
             (tests, scripts).
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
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


class MongoLocks:
    """The redis lock's three operations on a Mongo collection.

    One document per held lock: `{_id: key, token, expires_at}`. Taking it is an
    insert (the `_id` makes it unique), or taking over a document whose holder's
    time ran out. Extending and releasing both match the token, so a turn can
    never extend or delete a lock someone else holds. The TTL index only tidies
    up; expiry is decided by `expires_at` here, because Mongo's TTL monitor runs
    about once a minute.
    """

    def __init__(self, collection) -> None:
        self.collection = collection

    def ensure_indexes(self) -> None:
        self.collection.create_index("expires_at", expireAfterSeconds=0)

    @staticmethod
    def _until(ttl_seconds: int) -> datetime:
        return datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)

    def acquire(self, key: str, token: str, ttl_seconds: int) -> bool:
        from pymongo.errors import DuplicateKeyError

        try:
            self.collection.insert_one({"_id": key, "token": token, "expires_at": self._until(ttl_seconds)})
            return True
        except DuplicateKeyError:
            taken = self.collection.find_one_and_update(
                {"_id": key, "expires_at": {"$lte": datetime.now(timezone.utc)}},
                {"$set": {"token": token, "expires_at": self._until(ttl_seconds)}},
            )
            return taken is not None

    def extend(self, key: str, token: str, ttl_seconds: int) -> bool:
        result = self.collection.update_one(
            {"_id": key, "token": token}, {"$set": {"expires_at": self._until(ttl_seconds)}}
        )
        return result.matched_count > 0

    def release(self, key: str, token: str) -> None:
        self.collection.delete_one({"_id": key, "token": token})

    def ping(self) -> None:
        self.collection.database.client.admin.command("ping")


class TurnGate:
    def __init__(self, ttl_seconds: int, redis_client=None, mongo_locks: MongoLocks | None = None) -> None:
        self._ttl = ttl_seconds
        self._redis = redis_client
        self._mongo = mongo_locks if redis_client is None else None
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
            if self._mongo is not None:
                still_ours = await asyncio.to_thread(self._mongo.extend, key, token, self._ttl)
            else:
                still_ours = await self._extend(keys=[key], args=[token, self._ttl])
            if not still_ours:
                return  # no longer ours; nothing to keep alive

    @classmethod
    async def create(
        cls, redis_url: str, ttl_seconds: int, mongo_collection=None
    ) -> "TurnGate":
        """Build a gate: redis when REDIS_URL is set and reachable, otherwise
        Mongo when a collection is given, otherwise in-process."""
        fallback = cls._fallback(ttl_seconds, mongo_collection)
        if not redis_url:
            if fallback.backend == "memory":
                log.warning(
                    "neither REDIS_URL nor a Mongo collection was given — the "
                    "turn lock is in-process, correct for a single worker only"
                )
            return fallback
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
                "cannot reach redis at %s (%s: %s) — falling back to the %s "
                "turn lock",
                redis_url,
                type(exc).__name__,
                exc,
                fallback.backend,
            )
            return fallback

    @classmethod
    def _fallback(cls, ttl_seconds: int, mongo_collection) -> "TurnGate":
        if mongo_collection is None:
            return cls(ttl_seconds)
        locks = MongoLocks(mongo_collection)
        locks.ensure_indexes()
        return cls(ttl_seconds, mongo_locks=locks)

    @property
    def backend(self) -> str:
        if self._redis is not None:
            return "redis"
        return "mongo" if self._mongo is not None else "memory"

    @property
    def redis(self):
        """The connection, or None when this gate fell back to in-process.

        Exposed so the rate limiter can share it: same process, same server,
        and a second connection pool would buy nothing. It also means the two
        degrade together — if redis was unreachable at boot, the limiter falls
        back to the same backend the lock did, rather than one silently working
        and the other not.
        """
        return self._redis

    async def healthy(self) -> bool:
        """Probe the backend now, rather than reporting the boot-time choice."""
        if self._mongo is not None:
            try:
                await asyncio.to_thread(self._mongo.ping)
                return True
            except Exception as exc:
                log.warning("mongo health probe failed: %s: %s", type(exc).__name__, exc)
                return False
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
        if self._redis is not None or self._mongo is not None:
            token = uuid4().hex
            try:
                acquired = await self._acquire(key, token)
            except Exception as exc:
                # The lock backend went away after boot. Admitting the turn unguarded could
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
                # backend from hanging teardown.
                with anyio.CancelScope(shield=True):
                    with anyio.move_on_after(self._release_timeout):
                        try:
                            await self._release_held(key, token)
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

    async def _acquire(self, key: str, token: str) -> bool:
        if self._mongo is not None:
            return await asyncio.to_thread(self._mongo.acquire, key, token, self._ttl)
        return bool(await self._redis.set(key, token, nx=True, ex=self._ttl))

    async def _release_held(self, key: str, token: str) -> None:
        if self._mongo is not None:
            await asyncio.to_thread(self._mongo.release, key, token)
        else:
            await self._release(keys=[key], args=[token])

    async def aclose(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
