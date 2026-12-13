"""A session remembers its own conversation, turn to turn."""

from api_harness import as_user, new_session, stream, turn
from langchain_core.messages import AIMessage, HumanMessage


async def test_turn_two_sees_turn_one(client, users, model):
    alice, _ = users
    session_id = await new_session(client, alice)

    first = await turn(client, alice, session_id, "my name is Alice")
    second = await turn(client, alice, session_id, "what is my name?")

    assert first.json()["reply"] == "echo: my name is Alice (1 human messages)"
    assert second.json()["reply"] == "echo: what is my name? (2 human messages)"
    # What the model was actually sent on turn two: turn one's question and answer, then the new one.
    sent = [(type(m), m.text) for m in model.calls[-1] if isinstance(m, (HumanMessage, AIMessage))]
    assert sent == [(HumanMessage, "my name is Alice"), (AIMessage, "echo: my name is Alice (1 human messages)"),
                    (HumanMessage, "what is my name?")]

    session = (await client.get(f"/sessions/{session_id}", headers=as_user(alice))).json()
    assert [(m["role"], m["content"]) for m in session["messages"]] == [
        ("human", "my name is Alice"), ("ai", "echo: my name is Alice (1 human messages)"),
        ("human", "what is my name?"), ("ai", "echo: what is my name? (2 human messages)")]
    assert session["title"] == "my name is Alice"   # seeded from the first message


async def test_streamed_and_plain_turns_share_one_history(client, users):
    alice, _ = users
    session_id = await new_session(client, alice)
    await stream(client, alice, session_id, "streamed first")
    reply = (await turn(client, alice, session_id, "plain second")).json()["reply"]
    assert reply == "echo: plain second (2 human messages)"


async def test_sessions_do_not_share_memory(client, users):
    alice, _ = users
    one, two = await new_session(client, alice), await new_session(client, alice)
    await turn(client, alice, one, "remember the word pineapple")
    reply = (await turn(client, alice, two, "what word?")).json()["reply"]
    assert reply == "echo: what word? (1 human messages)"
    messages = (await client.get(f"/sessions/{two}", headers=as_user(alice))).json()["messages"]
    assert all("pineapple" not in m["content"] for m in messages)
