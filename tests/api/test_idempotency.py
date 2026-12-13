"""An Idempotency-Key replays the first attempt's answer instead of taking a second turn."""

from api_harness import as_user, new_session, sse_events, turn


async def test_a_replayed_key_returns_the_same_reply_without_calling_the_model(client, users, model):
    alice, _ = users
    session_id = await new_session(client, alice)
    key = {"Idempotency-Key": "attempt-1"}

    first = await turn(client, alice, session_id, "hello", headers=key)
    calls = len(model.calls)
    again = await turn(client, alice, session_id, "hello", headers=key)

    assert first.status_code == again.status_code == 200
    assert again.json() == first.json()
    assert len(model.calls) == calls
    runs = (await client.get(f"/sessions/{session_id}/runs", headers=as_user(alice))).json()["runs"]
    assert len(runs) == 1
    human = [m for m in (await client.get(f"/sessions/{session_id}", headers=as_user(alice))).json()["messages"]
             if m["role"] == "human"]
    assert len(human) == 1


async def test_a_new_key_is_a_new_turn(client, users, model):
    alice, _ = users
    session_id = await new_session(client, alice)
    await turn(client, alice, session_id, "hello", headers={"Idempotency-Key": "a"})
    second = await turn(client, alice, session_id, "hello", headers={"Idempotency-Key": "b"})
    assert second.json()["reply"] == "echo: hello (2 human messages)"


async def test_keys_are_per_session(client, users):
    alice, _ = users
    one, two = await new_session(client, alice), await new_session(client, alice)
    a = await turn(client, alice, one, "first", headers={"Idempotency-Key": "same"})
    b = await turn(client, alice, two, "second", headers={"Idempotency-Key": "same"})
    assert a.json()["reply"] != b.json()["reply"] and b.json()["session_id"] == two


async def test_a_streamed_turn_is_replayed_down_the_stream(client, users, model):
    alice, _ = users
    session_id = await new_session(client, alice)
    headers = {**as_user(alice), "Idempotency-Key": "stream-1"}

    first = sse_events((await client.post(f"/sessions/{session_id}/turns/stream", json={"message": "hi"},
                                          headers=headers)).text)
    calls = len(model.calls)
    again = sse_events((await client.post(f"/sessions/{session_id}/turns/stream", json={"message": "hi"},
                                          headers=headers)).text)

    said = "".join(data["text"] for name, data in first if name == "delta")
    assert [name for name, _ in again] == ["delta", "done"]
    assert again[0][1]["text"] == said
    assert again[1][1]["replayed"] is True and again[1][1]["run_id"] == first[-1][1]["run_id"]
    assert len(model.calls) == calls


async def test_one_key_on_both_routes_is_two_turns_not_a_wrong_replay(client, users, model):
    """The plain and streaming routes store different shapes, so a key is scoped to its route."""
    alice, _ = users
    session_id = await new_session(client, alice)
    key = {"Idempotency-Key": "shared"}
    plain = await turn(client, alice, session_id, "hello", headers=key)
    events = sse_events((await client.post(f"/sessions/{session_id}/turns/stream", json={"message": "hello"},
                                           headers={**as_user(alice), **key})).text)
    assert plain.json()["reply"].startswith("echo: hello")
    assert [name for name, _ in events][-1] == "done" and not events[-1][1].get("replayed")


async def test_deleting_a_session_forgets_its_keys(client, users):
    from lantern.app import app
    alice, _ = users
    session_id = await new_session(client, alice)
    await turn(client, alice, session_id, "hello", headers={"Idempotency-Key": "k"})
    await client.delete(f"/sessions/{session_id}", headers=as_user(alice))
    assert app.state.idempotency.collection.count_documents({"session_id": session_id}) == 0
