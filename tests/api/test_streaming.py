"""The SSE contract: tool_start, tool, delta(s), done — and only the main agent's words as deltas."""

import json

from api_harness import as_user, call, new_session, sse_events, stream


async def test_a_tool_turn_streams_tool_start_tool_deltas_then_done(client, users):
    alice, _ = users
    session_id = await new_session(client, alice)

    events = await stream(client, alice, session_id, call("read_file", file_path="/files/hours.txt"))
    names = [name for name, _ in events]

    assert names[0] == "tool_start" and names[1] == "tool"
    assert set(names[2:-1]) == {"delta"} and len(names[2:-1]) > 1
    assert names[-1] == "done"
    start, tool, done = events[0][1], events[1][1], events[-1][1]
    assert start["name"] == "read_file" and start["id"]
    assert tool["role"] == "tool" and tool["tool_name"] == "read_file" and "HOURS-MARKER" in tool["content"]

    said = "".join(data["text"] for name, data in events if name == "delta")
    assert said.startswith("done: ") and "HOURS-MARKER" in said
    assert done["ok"] is True and done["run_id"]
    assert {"latency", "cost", "steps", "model"} <= set(done)

    # The streamed words are the saved answer, and the run is recorded against the caller.
    messages = (await client.get(f"/sessions/{session_id}", headers=as_user(alice))).json()["messages"]
    assert messages[-1] == {"role": "ai", "content": said}
    run = (await client.get(f"/runs/{done['run_id']}", headers=as_user(alice))).json()
    assert run["user_id"] == alice and run["session_id"] == session_id
    assert run["status"] == "ok" and run["reply"] == said


async def test_a_plain_answer_streams_deltas_then_done(client, users):
    alice, _ = users
    session_id = await new_session(client, alice)
    events = await stream(client, alice, session_id, "hi there")
    assert {name for name, _ in events[:-1]} == {"delta"} and events[-1][0] == "done"
    assert "".join(data["text"] for _, data in events[:-1]) == "echo: hi there (1 human messages)"


async def test_a_sub_agents_words_are_not_streamed_as_the_answer(client, users, model):
    """`task` runs a sub-agent on the same (fake) model. Its own echo comes back as the tool result, not
    as deltas: only the main agent talks to the person."""
    alice, _ = users
    session_id = await new_session(client, alice)

    events = await stream(client, alice, session_id, call(
        "task", description="SUBAGENT-QUESTION", subagent_type="general-purpose"))

    tool = next(data for name, data in events if name == "tool")
    assert tool["tool_name"] == "task" and "echo: SUBAGENT-QUESTION" in tool["content"]
    said = "".join(data["text"] for name, data in events if name == "delta")
    assert said.startswith("done: ") and said.count("echo: SUBAGENT-QUESTION") == 1   # once, inside the answer
    assert [name for name, _ in events if name == "tool_start"] == ["tool_start"]   # the sub-agent's are hidden


async def test_a_stream_for_a_failed_turn_ends_in_an_error_event(client, users, model, monkeypatch):
    alice, _ = users
    session_id = await new_session(client, alice)

    def broken(self, messages):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(type(model), "_reply", broken)
    response = await client.post(f"/sessions/{session_id}/turns/stream", json={"message": "hi"},
                                 headers=as_user(alice))
    events = sse_events(response.text)

    assert response.status_code == 200 and [name for name, _ in events] == ["error"]
    assert "provider exploded" in events[0][1]["error"]
    [run] = (await client.get(f"/sessions/{session_id}/runs", headers=as_user(alice))).json()["runs"]
    assert run["status"] == "error" and run["user_id"] == alice


async def test_sse_data_is_json_on_one_line(client, users):
    alice, _ = users
    session_id = await new_session(client, alice)
    response = await client.post(f"/sessions/{session_id}/turns/stream",
                                 json={"message": "line one\nline two"}, headers=as_user(alice))
    assert response.headers["content-type"].startswith("text/event-stream")
    for line in response.text.splitlines():
        if line.startswith("data:"):
            json.loads(line[len("data:"):])
