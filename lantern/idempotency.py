"""Making a retried turn the same turn, rather than a second one.

A turn is not a safe thing to repeat. It appends to the transcript, it calls a
model, and it bills. But the network between a phone and this service fails
often enough that clients retry by default — and a retry after a response was
lost in transit is indistinguishable, from here, from a person sending the same
thing twice.

So the client names the attempt. `Idempotency-Key: <something unique>` on a turn
request means "this is attempt one of a request I may send again"; a repeat with
the same key returns the first attempt's answer instead of taking another turn.

Scoped to the session, not global. The endpoint is already session-scoped, two
clients cannot collide on a careless key like "1", and the record dies with the
conversation.

Three states, and the middle one is the point:

  * unknown   — nobody has claimed this key. Take the turn.
  * pending   — claimed, still running. The first attempt is in flight; a retry
                must not start a second. 409, retryable.
  * complete  — the answer is here. Return it verbatim, without a model call.

`claim` is the whole concurrency story: a unique index makes the insert itself
the mutual exclusion, so two simultaneous retries cannot both decide they are
first. There is no read-then-write to race.

This is also what makes a dropped stream recoverable. A streamed turn now
survives its client (see app.stream_turn), so the reply exists whether or not
anyone was listening for it — and the retry that a disconnected client sends
anyway is precisely the request that should hand it back.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

# Long enough to outlive any retry a client would sensibly make, short enough
# that these never become storage worth thinking about. A key reused after this
# is simply a new request.
DEFAULT_TTL_SECONDS = 24 * 60 * 60

PENDING = "pending"
COMPLETE = "complete"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class IdempotencyStore:
    """Claimed keys in Mongo. Writes are off-thread — pymongo blocks."""

    def __init__(
        self, client: MongoClient, db_name: str, collection: str, ttl_seconds: int = DEFAULT_TTL_SECONDS
    ) -> None:
        self.collection: Collection = client[db_name][collection]
        self._ttl = ttl_seconds

    async def ensure_indexes(self) -> None:
        def build() -> None:
            # The uniqueness *is* the lock. Two concurrent retries both try to
            # insert; exactly one succeeds and the other is told it is a repeat.
            self.collection.create_index(
                [("session_id", ASCENDING), ("key", ASCENDING)], unique=True
            )
            self.collection.create_index(
                [("created_at", ASCENDING)], expireAfterSeconds=self._ttl
            )

        await asyncio.to_thread(build)

    async def claim(self, session_id: str, key: str) -> dict | None:
        """Take the key, or return whoever already has it.

        None means it is yours and you should take the turn. A record means this
        is a repeat: `pending` if the first attempt is still running, `complete`
        with a `response` if it finished.
        """

        def run() -> dict | None:
            try:
                self.collection.insert_one(
                    {
                        "session_id": session_id,
                        "key": key,
                        "status": PENDING,
                        "response": None,
                        "created_at": _now(),
                    }
                )
                return None
            except DuplicateKeyError:
                return self.collection.find_one(
                    {"session_id": session_id, "key": key}, {"_id": False}
                )

        return await asyncio.to_thread(run)

    async def complete(self, session_id: str, key: str, response: dict) -> None:
        """Attach the answer, so a later retry can be given it."""
        await asyncio.to_thread(
            self.collection.update_one,
            {"session_id": session_id, "key": key},
            {"$set": {"status": COMPLETE, "response": response}},
        )

    async def delete_session(self, session_id: str) -> None:
        """Forget every key of a deleted session."""
        await asyncio.to_thread(self.collection.delete_many, {"session_id": session_id})

    async def release(self, session_id: str, key: str) -> None:
        """Drop a claim whose turn did not produce an answer.

        A turn that failed must not leave its key pending: the client's retry —
        the entire reason it sent a key — would be refused as a duplicate of
        something that never happened, and stay refused until the TTL. Failures
        are exactly when a retry is most warranted, so the key goes back.
        """
        await asyncio.to_thread(
            self.collection.delete_one, {"session_id": session_id, "key": key}
        )
