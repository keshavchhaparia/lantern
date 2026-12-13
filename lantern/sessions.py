"""Which conversations exist, and whose they are.

LangGraph's checkpointer already stores a session's *state* — the messages, the
agent's scratch files, its todo list. What it cannot answer is "what conversations
does this person have", because a checkpoint is addressed by `thread_id` and
nothing else: there is no index from a user to their threads, and the only way
to build one would be to query langgraph's own document layout, which is its
business to change. So this is a small index of our own, alongside it.

The record is deliberately thin. It holds what a conversation *list* needs —
whose it is, which agent, when it last moved — and nothing that already lives in
the checkpoint. The transcript is not duplicated here.

**Every session has an owner, and only its owner can reach it.** Lantern takes
the owner from the X-User-Id header (app.py), which the caller is trusted to set
once it has passed API_KEY. `get_owned` answers None for another person's
session exactly as for one that does not exist, so nobody can even learn that
someone else's id is real. Listing is always one owner's: there is no "every
session" view over HTTP.

Every session route reads this record first (the ownership check), so the turn
path takes the owner from it for the run record and needs no second read.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection


def _now() -> datetime:
    return datetime.now(timezone.utc)


def title_from(message: str, limit: int) -> str:
    """A conversation's name, taken from the message that started it.

    Seeded rather than generated. A model-written title is nicer, and it is also
    a model call: cost on every new conversation, a failure mode on the turn
    that matters most, and either latency on the critical path or a background
    task to get it off. The first message is free, always available, and is what
    the person actually asked — it is wrong far less often than it is inelegant.
    `PATCH /sessions/{id}` is there for a client that wants better.

    Broken on a word boundary where there is one to break on, because a title
    cut mid-word reads like a bug.
    """
    flattened = " ".join(message.split())
    if len(flattened) <= limit:
        return flattened
    clipped = flattened[:limit]
    # Only honour the boundary if it is not so early that the title says
    # nothing — one very long first word should still be cut.
    if (space := clipped.rfind(" ")) > limit // 2:
        clipped = clipped[:space]
    return clipped.rstrip(",.;:!?-") + "…"


class SessionStore:
    """Session records in Mongo. Writes are off-thread — pymongo blocks."""

    def __init__(
        self, client: MongoClient, db_name: str, collection: str, ttl_seconds: int | None = None
    ) -> None:
        self.collection: Collection = client[db_name][collection]
        self._ttl = ttl_seconds

    async def ensure_indexes(self) -> None:
        def build() -> None:
            self.collection.create_index(
                [("session_id", ASCENDING)], unique=True
            )
            # The listing sort key. `session_id` breaks ties within a
            # millisecond so the keyset cursor can neither repeat nor skip —
            # same reasoning as `seq` on a run record.
            self.collection.create_index(
                [
                    ("user_id", ASCENDING),
                    ("last_turn_at", DESCENDING),
                    ("session_id", DESCENDING),
                ]
            )
            if self._ttl:
                # Matched to CHECKPOINT_TTL_SECONDS if you set both: an index
                # row outliving its checkpoint lists a conversation whose
                # transcript has already expired.
                self.collection.create_index(
                    [("last_turn_at", ASCENDING)], expireAfterSeconds=self._ttl
                )

        await asyncio.to_thread(build)

    async def create(
        self, session_id: str, agent_id: str, user_id: str | None
    ) -> dict:
        now = _now()
        record = {
            "session_id": session_id,
            "user_id": user_id,
            "agent_id": agent_id,
            # Filled in from the first message when the first turn lands, or
            # by an explicit PATCH. Null means the conversation has not started.
            "title": None,
            "created_at": now,
            # Seeded to created_at rather than left null, so a session with no
            # turns yet still sorts into the list instead of vanishing from it.
            "last_turn_at": now,
            "turn_count": 0,
        }
        await asyncio.to_thread(self.collection.insert_one, dict(record))
        return record

    async def touch(self, session_id: str, title_seed: str | None = None) -> None:
        """Record that a turn happened. Ordering for the conversation list.

        `title_seed` is applied only to a session that has no title yet, so the
        naming happens on the first turn and no later one renames the
        conversation under the user — nor overwrites a title they set
        themselves. The filter does that atomically rather than by reading
        first, which would race two concurrent first turns.
        """

        def run() -> None:
            self.collection.update_one(
                {"session_id": session_id},
                {"$set": {"last_turn_at": _now()}, "$inc": {"turn_count": 1}},
            )
            if title_seed:
                self.collection.update_one(
                    {"session_id": session_id, "title": None},
                    {"$set": {"title": title_seed}},
                )

        await asyncio.to_thread(run)

    async def set_title(self, session_id: str, title: str) -> bool:
        """Rename a conversation. False if there is no such session."""
        result = await asyncio.to_thread(
            self.collection.update_one,
            {"session_id": session_id},
            {"$set": {"title": title}},
        )
        return result.matched_count > 0

    async def get(self, session_id: str) -> dict | None:
        return await asyncio.to_thread(
            self.collection.find_one, {"session_id": session_id}, {"_id": False}
        )

    async def get_owned(self, user_id: str, session_id: str) -> dict | None:
        """The session if `user_id` owns it; None otherwise, and the same None
        whether it belongs to someone else or does not exist at all."""
        return await asyncio.to_thread(
            self.collection.find_one,
            {"session_id": session_id, "user_id": user_id},
            {"_id": False},
        )

    async def delete(self, session_id: str) -> None:
        await asyncio.to_thread(
            self.collection.delete_one, {"session_id": session_id}
        )

    async def list(
        self,
        user_id: str,
        limit: int = 50,
        cursor: dict | None = None,
    ) -> tuple[list[dict], dict | None]:
        """One owner's sessions, most recently active first, with a keyset cursor."""
        criteria: dict = {"user_id": user_id}
        if cursor:
            # Strictly "older than" the last row returned.
            criteria["$or"] = [
                {"last_turn_at": {"$lt": cursor["last_turn_at"]}},
                {
                    "last_turn_at": cursor["last_turn_at"],
                    "session_id": {"$lt": cursor["session_id"]},
                },
            ]

        def fetch() -> list[dict]:
            return list(
                self.collection.find(criteria, {"_id": False})
                .sort(
                    [("last_turn_at", DESCENDING), ("session_id", DESCENDING)]
                )
                .limit(limit)
            )

        sessions = await asyncio.to_thread(fetch)
        # Only hand back a cursor when the page was full — otherwise the caller
        # is at the end and another request would just return nothing.
        next_cursor = (
            {
                "last_turn_at": sessions[-1]["last_turn_at"],
                "session_id": sessions[-1]["session_id"],
            }
            if len(sessions) == limit
            else None
        )
        return sessions, next_cursor

