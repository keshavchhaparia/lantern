"""Many sessions at once, one turn at a time per session."""

import asyncio

from api_harness import as_user, call, new_session, sse_events, stream, turn


async def test_two_users_turns_at_once_each_get_their_own_answer(client, users, model):
    alice, bob = users
    model.delay = 0.2   # long enough that the two turns overlap
    alices, bobs = await new_session(client, alice), await new_session(client, bob)

    a, b = await asyncio.gather(
        turn(client, alice, alices, call("read_file", file_path="/files/hours.txt")),
        turn(client, bob, bobs, call("read_file", file_path="/files/policy.md")))

    assert a.status_code == b.status_code == 200
    assert "HOURS-MARKER" in a.json()["reply"] and "POLICY-MARKER" not in a.json()["reply"]
    assert "POLICY-MARKER" in b.json()["reply"] and "HOURS-MARKER" not in b.json()["reply"]


async def test_two_streams_at_once_each_get_their_own_deltas(client, users, model):
    alice, bob = users
    model.delay = 0.1
    alices, bobs = await new_session(client, alice), await new_session(client, bob)

    a, b = await asyncio.gather(stream(client, alice, alices, "apples"), stream(client, bob, bobs, "bananas"))

    def said(events):
        assert events[-1][0] == "done", events
        return "".join(data["text"] for name, data in events if name == "delta")

    assert said(a) == "echo: apples (1 human messages)"
    assert said(b) == "echo: bananas (1 human messages)"


async def test_a_scratch_file_stays_in_the_session_that_wrote_it(client, users, model, agent_dir):
    alice, bob = users
    model.delay = 0.1
    alices, bobs = await new_session(client, alice), await new_session(client, bob)

    # Both write the same scratch path at the same time.
    a, b = await asyncio.gather(
        turn(client, alice, alices, call("write_file", file_path="/notes/scratch.txt", content="ALICE-SECRET")),
        turn(client, bob, bobs, call("write_file", file_path="/notes/scratch.txt", content="BOB-NOTE")))
    assert a.status_code == b.status_code == 200
    assert "Error" not in a.json()["reply"] and "Error" not in b.json()["reply"]

    look = "\n".join([call("ls", path="/notes"), call("read_file", file_path="/notes/scratch.txt"),
                      call("grep", pattern="SECRET", path="/")])
    bobs_view = (await turn(client, bob, bobs, look)).json()["reply"]
    alices_view = (await turn(client, alice, alices, look)).json()["reply"]

    assert "ALICE-SECRET" not in bobs_view and "BOB-NOTE" in bobs_view
    assert "ALICE-SECRET" in alices_view and "BOB-NOTE" not in alices_view
    # Scratch lives in the checkpoint, never on disk next to the files.
    assert sorted(p.name for p in agent_dir.rglob("*")) == ["AGENTS.md", "files", "hours.txt", "policy.md"]

    # A brand-new session of bob's sees no scratch at all.
    fresh = await new_session(client, bob)
    fresh_view = (await turn(client, bob, fresh, call("read_file", file_path="/notes/scratch.txt"))).json()
    assert "not found" in fresh_view["reply"] and "BOB-NOTE" not in fresh_view["reply"]


async def test_a_second_turn_on_a_busy_session_is_409(client, users, model):
    alice, _ = users
    model.delay = 1.0
    session_id = await new_session(client, alice)

    async def second():
        await asyncio.sleep(0.3)
        return await turn(client, alice, session_id, "second")

    first, busy = await asyncio.gather(turn(client, alice, session_id, "first"), second())

    assert first.status_code == 200 and first.json()["reply"] == "echo: first (1 human messages)"
    assert busy.status_code == 409, busy.text
    runs = (await client.get(f"/sessions/{session_id}/runs", headers=as_user(alice))).json()["runs"]
    assert sorted(r["status"] for r in runs) == ["ok", "rejected"]
    # Only the first turn made it into the conversation, and the lock is free again.
    model.delay = 0
    again = await turn(client, alice, session_id, "third")
    assert again.json()["reply"] == "echo: third (2 human messages)"


async def test_a_second_stream_on_a_busy_session_gets_an_error_event(client, users, model):
    alice, _ = users
    model.delay = 1.0
    session_id = await new_session(client, alice)

    async def second():
        await asyncio.sleep(0.3)
        return await stream(client, alice, session_id, "second")

    first, busy = await asyncio.gather(stream(client, alice, session_id, "first"), second())

    assert first[-1][0] == "done"
    assert [name for name, _ in busy] == ["error"]
    assert "in flight" in busy[0][1]["error"]


async def test_a_plain_turn_during_a_stream_on_the_same_session_is_409(client, users, model):
    alice, _ = users
    model.delay = 1.0
    session_id = await new_session(client, alice)

    async def second():
        await asyncio.sleep(0.3)
        return await turn(client, alice, session_id, "second")

    streamed, busy = await asyncio.gather(
        client.post(f"/sessions/{session_id}/turns/stream", json={"message": "first"}, headers=as_user(alice)),
        second())

    assert sse_events(streamed.text)[-1][0] == "done"
    assert busy.status_code == 409


async def test_different_sessions_of_one_user_do_not_block_each_other(client, users, model):
    alice, _ = users
    model.delay = 0.5
    one, two = await new_session(client, alice), await new_session(client, alice)
    a, b = await asyncio.gather(turn(client, alice, one, "one"), turn(client, alice, two, "two"))
    assert (a.status_code, b.status_code) == (200, 200)
