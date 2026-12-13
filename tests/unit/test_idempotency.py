"""A retried turn is the same turn, not a second one.

These test the store underneath directly: the
three states (unknown, pending, complete) and the claim that makes them safe.
"""

from __future__ import annotations

import asyncio

import pytest

from lantern.idempotency import COMPLETE, PENDING, IdempotencyStore


@pytest.fixture
async def store(mongo, db_name):
    store = IdempotencyStore(mongo, db_name, "idempotency")
    store.collection.drop()
    await store.ensure_indexes()
    return store


async def test_an_unknown_key_is_yours(store):
    assert await store.claim("s1", "k1") is None


async def test_a_claimed_key_is_pending_until_completed(store):
    """A retry while the first attempt is in flight must not start a second."""
    await store.claim("s1", "k1")
    again = await store.claim("s1", "k1")
    assert again["status"] == PENDING
    assert again["response"] is None


async def test_a_completed_key_hands_back_the_first_answer(store):
    await store.claim("s1", "k1")
    await store.complete("s1", "k1", {"run_id": "r1", "reply": "hello"})

    again = await store.claim("s1", "k1")
    assert again["status"] == COMPLETE
    assert again["response"] == {"run_id": "r1", "reply": "hello"}


async def test_keys_are_scoped_to_their_session(store):
    """Two clients using the same careless key ("1") must not collide."""
    assert await store.claim("one", "1") is None
    assert await store.claim("two", "1") is None


async def test_a_released_key_can_be_claimed_again(store):
    """A failed turn must not leave its key pending, or the retry it was sent
    for is refused as a duplicate of something that never happened."""
    await store.claim("s1", "k1")
    await store.release("s1", "k1")
    assert await store.claim("s1", "k1") is None


async def test_exactly_one_of_many_concurrent_claims_wins(store):
    """The unique index is the lock: no read-then-write to race."""
    results = await asyncio.gather(*(store.claim("s1", "race") for _ in range(10)))
    assert sum(result is None for result in results) == 1


async def test_the_collection_name_is_the_one_given(mongo, db_name):
    store = IdempotencyStore(mongo, db_name, "lantern_idempotency_named")
    assert store.collection.name == "lantern_idempotency_named"
    assert store.collection.database.name == db_name
