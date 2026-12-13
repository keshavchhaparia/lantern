"""The session index: which conversations exist, and whose they are."""

from __future__ import annotations

import asyncio

import pytest

from lantern.sessions import SessionStore, title_from


@pytest.fixture
async def store(mongo, db_name):
    store = SessionStore(mongo, db_name, "sessions")
    store.collection.drop()
    await store.ensure_indexes()
    return store


# ── ownership ────────────────────────────────────────────────────────────────


async def test_the_owner_gets_their_session(store):
    await store.create("s1", "lantern", "alice")
    record = await store.get_owned("alice", "s1")
    assert record["session_id"] == "s1"
    assert record["user_id"] == "alice"
    assert "_id" not in record


async def test_another_user_gets_none(store):
    await store.create("s1", "lantern", "alice")
    assert await store.get_owned("mallory", "s1") is None


async def test_a_missing_session_gets_the_same_none(store):
    """Nobody can learn that someone else's id is real: a stranger's session
    and a nonexistent one look identical."""
    await store.create("s1", "lantern", "alice")
    assert await store.get_owned("mallory", "s1") == await store.get_owned(
        "mallory", "no-such-session"
    )
    assert await store.get_owned("alice", "no-such-session") is None


# ── the record ───────────────────────────────────────────────────────────────


async def test_touch_counts_turns_and_seeds_the_title_once(store):
    """The first turn names the conversation; no later one renames it."""
    await store.create("s1", "lantern", "alice")
    await store.touch("s1", title_seed="first question")
    await store.touch("s1", title_seed="second question")

    record = await store.get("s1")
    assert record["turn_count"] == 2
    assert record["title"] == "first question"


async def test_an_explicit_title_is_not_overwritten_by_a_turn(store):
    await store.create("s1", "lantern", "alice")
    assert await store.set_title("s1", "my title") is True
    await store.touch("s1", title_seed="the first message")
    assert (await store.get("s1"))["title"] == "my title"


async def test_set_title_reports_a_missing_session(store):
    assert await store.set_title("nope", "x") is False


async def test_list_is_one_owners_newest_first(store):
    for sid in ("a1", "a2", "a3"):
        await store.create(sid, "lantern", "alice")
    await store.create("b1", "lantern", "bob")
    await asyncio.sleep(0.01)  # mongo keeps milliseconds; step past the creates
    await store.touch("a1")  # now the most recently active

    sessions, cursor = await store.list(user_id="alice")
    assert [s["session_id"] for s in sessions][0] == "a1"
    assert {s["user_id"] for s in sessions} == {"alice"}
    assert cursor is None


async def test_list_cursor_walks_every_session_exactly_once(store):
    for i in range(5):
        await store.create(f"s{i}", "lantern", "alice")

    seen, cursor = [], None
    while True:
        page, cursor = await store.list(user_id="alice", limit=2, cursor=cursor)
        seen += [s["session_id"] for s in page]
        if cursor is None:
            break
    assert sorted(seen) == [f"s{i}" for i in range(5)]


async def test_a_user_called_anonymous_lists_their_own_sessions(store):
    """Every session has an owner, so "anonymous" is an ordinary user id, not
    a filter for sessions without one."""
    await store.create("theirs", "lantern", "anonymous")
    await store.create("alices", "lantern", "alice")
    sessions, _ = await store.list(user_id="anonymous")
    assert [s["session_id"] for s in sessions] == ["theirs"]


async def test_delete_removes_the_record(store):
    await store.create("s1", "lantern", "alice")
    await store.delete("s1")
    assert await store.get("s1") is None


# ── titles ───────────────────────────────────────────────────────────────────


def test_a_short_message_is_its_own_title():
    assert title_from("  what   is\nthis? ", 60) == "what is this?"


def test_a_long_message_is_cut_on_a_word_boundary():
    title = title_from("the quick brown fox jumps over the lazy dog", 20)
    assert title == "the quick brown fox…"


def test_one_very_long_word_is_still_cut():
    assert title_from("x" * 100, 10) == "x" * 10 + "…"
