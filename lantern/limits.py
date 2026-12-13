"""Per-user ceilings on turns and on spend.

Nothing here manages throughput. These are the bounds that stop an accident
becoming an invoice: a client wedged in a retry loop, a script with no sleep, a
user who discovered the API. A person having a conversation cannot reach them.

Two counters over one rolling window, keyed the same way:

  * turns — how many turns were admitted
  * cost  — what those turns actually cost, in USD, read from the run record
            after the fact rather than estimated before it

Cost is the one that matters, because a turn's price varies by three orders of
magnitude across models: 60 turns on gpt-4o-mini is a fifth of a cent, and 60
turns on a frontier model with a long context is real money. A turn limit alone
would let the expensive case through and stop the cheap one.

It is necessarily retrospective — you cannot know what a turn cost until it has
run — so the guarantee is "one turn of overshoot", not a hard ceiling. The turn
that crosses the line completes and is billed; the next one is refused. For a
bound whose job is catching a loop, stopping at N+1 is the same as stopping at N.

Three backends, same interface, mirroring turns.py:
  * redis  — correct across processes/replicas. Used when REDIS_URL is set.
  * mongo  — also correct across processes/replicas. Used without redis.
  * memory — correct for a single process only (tests, scripts).

**Keying.** By user. Every Lantern request names its user (X-User-Id, behind
API_KEY), so the count follows the person across all their sessions and opening
a new session does not reset it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone

log = logging.getLogger("lantern.limits")


class RateLimited(RuntimeError):
    """A key is over one of its ceilings.

    Carries what was hit and when to come back, so the API can answer with a
    reason a client can act on instead of a bare 429.
    """

    def __init__(self, key: str, what: str, limit: float, retry_after: int) -> None:
        super().__init__(f"{key} is over its {what} limit of {limit}")
        self.key = key
        self.what = what
        self.limit = limit
        self.retry_after = retry_after


# Increment a counter and set its expiry only when the counter is new, so the
# window rolls from the first event rather than being pushed forward by every
# subsequent one. `INCRBYFLOAT` then `EXPIRE` as two calls would reset the TTL
# on every turn and the window would never close under sustained traffic.
_BUMP_LUA = """
local current = redis.call('INCRBYFLOAT', KEYS[1], ARGV[1])
if redis.call('TTL', KEYS[1]) < 0 then
  redis.call('EXPIRE', KEYS[1], ARGV[2])
end
return tostring(current)
"""


class UserLimiter:
    def __init__(
        self,
        window_seconds: int,
        turn_limit: int,
        cost_limit_usd: float,
        redis_client=None,
        mongo_collection=None,
    ) -> None:
        self._window = window_seconds
        self._turns = turn_limit
        self._cost = cost_limit_usd
        self._redis = redis_client
        # Counters as {_id: key, value, expires_at}; used only without redis.
        self._mongo = mongo_collection if redis_client is None else None
        self._bump = redis_client.register_script(_BUMP_LUA) if redis_client else None
        # backend == "memory": {key: (expires_at, value)}
        self._local: dict[str, tuple[float, float]] = {}

    @classmethod
    def create(
        cls,
        window_seconds: int,
        turn_limit: int,
        cost_limit_usd: float,
        redis_client=None,
        mongo_collection=None,
    ) -> "UserLimiter":
        """Share the turn gate's redis rather than opening a second one — same
        process, same server, and one connection is enough for both."""
        return cls(window_seconds, turn_limit, cost_limit_usd, redis_client, mongo_collection)

    @property
    def backend(self) -> str:
        if self._redis is not None:
            return "redis"
        return "mongo" if self._mongo is not None else "memory"

    @property
    def enabled(self) -> bool:
        return self._turns > 0 or self._cost > 0

    def _sweep(self) -> None:
        now = time.monotonic()
        for key in [k for k, (expires, _) in self._local.items() if expires <= now]:
            del self._local[key]

    def _mongo_bump(self, key: str, amount: float) -> float:
        """One atomic update: add to a live window, or start a new one when the
        counter is missing or its window has closed. Same rule as _BUMP_LUA:
        the window rolls from its first event and later ones do not extend it."""
        from pymongo import ReturnDocument

        now = datetime.now(timezone.utc)
        live = {"$gt": ["$expires_at", now]}
        doc = self._mongo.find_one_and_update(
            {"_id": key},
            [{"$set": {
                "value": {"$cond": [live, {"$add": ["$value", amount]}, amount]},
                "expires_at": {"$cond": [live, "$expires_at", now + timedelta(seconds=self._window)]},
            }}],
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
        return float(doc["value"])

    def _mongo_peek(self, key: str) -> float:
        doc = self._mongo.find_one({"_id": key})
        if not doc or doc["expires_at"].replace(tzinfo=timezone.utc) <= datetime.now(timezone.utc):
            return 0.0
        return float(doc["value"])

    async def _bump_by(self, key: str, amount: float) -> float:
        """Add to a counter, returning its new value. Creates the window."""
        if self._mongo is not None:
            try:
                return await asyncio.to_thread(self._mongo_bump, key, amount)
            except Exception as exc:
                log.warning("rate limit backend unreachable (%s: %s) — allowing the turn",
                            type(exc).__name__, exc)
                return 0.0  # fail open, as below
        if self._redis is not None:
            try:
                value = await self._bump(keys=[key], args=[amount, self._window])
                return float(value)
            except Exception as exc:
                # Unlike the turn lock, a limiter that cannot reach redis must
                # fail OPEN. Refusing every turn because a counter is
                # unreachable turns a spend guard into an outage, and the thing
                # it protects against is rare while the outage would be total.
                log.warning(
                    "rate limit backend unreachable (%s: %s) — allowing the "
                    "turn; limits are not being enforced",
                    type(exc).__name__,
                    exc,
                )
                return 0.0

        self._sweep()
        now = time.monotonic()
        expires, current = self._local.get(key, (now + self._window, 0.0))
        if expires <= now:
            expires, current = now + self._window, 0.0
        current += amount
        self._local[key] = (expires, current)
        return current

    async def _peek(self, key: str) -> float:
        if self._mongo is not None:
            try:
                return await asyncio.to_thread(self._mongo_peek, key)
            except Exception:
                return 0.0  # fail open
        if self._redis is not None:
            try:
                value = await self._redis.get(key)
                return float(value) if value else 0.0
            except Exception:
                return 0.0  # fail open, as above
        self._sweep()
        expires, current = self._local.get(key, (0.0, 0.0))
        return current if expires > time.monotonic() else 0.0

    async def check_and_count(self, key: str) -> None:
        """Admit a turn for `key`, or raise RateLimited.

        Spend is checked before the turn and counted after it (`record_cost`),
        so what is read here is what previous turns in this window actually
        cost. Turns are counted here, because admitting one is the event.
        """
        if not self.enabled:
            return

        if self._cost > 0:
            spent = await self._peek(f"lantern:spend:{key}")
            if spent >= self._cost:
                raise RateLimited(key, "spend", self._cost, self._window)

        if self._turns > 0:
            used = await self._bump_by(f"lantern:turns:{key}", 1.0)
            if used > self._turns:
                raise RateLimited(key, "turn", self._turns, self._window)

    async def record_cost(self, key: str, usd: float) -> None:
        """Add a finished turn's real cost to the window.

        Called after the run record exists, so this is the priced total of every
        model call the turn made — the answer *and* any compaction — not an
        estimate. Never raises: a turn that committed must not fail on
        bookkeeping.
        """
        if self._cost <= 0 or not usd:
            return
        try:
            await self._bump_by(f"lantern:spend:{key}", float(usd))
        except Exception:
            log.exception("could not record spend for %s", key)


def key_for(user_id: str | None, session_id: str) -> str:
    """What to count against: the user. The session is a fallback kept for a
    caller with no user id, which Lantern's routes never let through."""
    return f"user:{user_id}" if user_id else f"session:{session_id}"


class Limits:
    """Every ceiling a turn must pass, each over its own window:

      * per user, per minute — catches a runaway loop (USER_LIMIT_*)
      * per user, per day    — one person cannot spend all day (USER_DAILY_*)
      * everyone, per day    — the provider key's total (GLOBAL_DAILY_COST_LIMIT_USD)

    Each limiter counts under its own key prefix, so the windows never share a
    counter. A ceiling of 0 switches that one off.
    """

    DAY = 24 * 60 * 60

    def __init__(self, checks: list[tuple[UserLimiter, str]]) -> None:
        # (limiter, key template); "{user}" is filled with the caller's key.
        self._checks = checks

    @classmethod
    def create(cls, settings, redis_client=None, mongo_collection=None) -> "Limits":
        """Counters in redis when there is one, else in `mongo_collection` (with
        a TTL index that tidies closed windows), else in process memory."""
        if redis_client is None and mongo_collection is not None:
            mongo_collection.create_index("expires_at", expireAfterSeconds=0)
        shared = dict(redis_client=redis_client, mongo_collection=mongo_collection)
        return cls([
            (UserLimiter.create(settings.user_limit_window_seconds, settings.user_turn_limit,
                                settings.user_cost_limit_usd, **shared), "{user}"),
            (UserLimiter.create(cls.DAY, settings.user_daily_turn_limit,
                                settings.user_daily_cost_limit_usd, **shared), "day:{user}"),
            (UserLimiter.create(cls.DAY, 0, settings.global_daily_cost_limit_usd, **shared), "day:global"),
        ])

    @property
    def backend(self) -> str:
        return self._checks[0][0].backend

    async def check_and_count(self, key: str) -> None:
        for limiter, template in self._checks:
            await limiter.check_and_count(template.format(user=key))

    async def record_cost(self, key: str, usd: float) -> None:
        for limiter, template in self._checks:
            await limiter.record_cost(template.format(user=key), usd)
