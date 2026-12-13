"""The spend and turn ceilings, as a caller meets them: 429 with Retry-After on a plain turn, an error
event on a stream, and the model never called."""

from types import SimpleNamespace

from api_harness import new_session, stream, turn

from lantern.app import app
from lantern.limits import Limits


def ceilings(**overrides) -> Limits:
    values = dict(user_limit_window_seconds=60, user_turn_limit=0, user_cost_limit_usd=0,
                  user_daily_turn_limit=0, user_daily_cost_limit_usd=0, global_daily_cost_limit_usd=0)
    values.update(overrides)
    return Limits.create(SimpleNamespace(**values))


async def test_the_daily_turn_limit_answers_429_and_spares_the_model(client, users, model):
    alice, _ = users
    app.state.limits = ceilings(user_daily_turn_limit=1)
    session_id = await new_session(client, alice)
    assert (await turn(client, alice, session_id, "one")).status_code == 200
    calls = len(model.calls)

    refused = await turn(client, alice, session_id, "two")
    assert refused.status_code == 429
    assert refused.headers["Retry-After"] == str(Limits.DAY)
    assert len(model.calls) == calls


async def test_the_global_spend_limit_stops_every_user(client, users):
    """Once everyone together has spent the day's budget on the key, nobody gets another turn."""
    alice, bob = users
    app.state.limits = ceilings(global_daily_cost_limit_usd=1.0)
    await app.state.limits.record_cost(f"user:{alice}", 1.5)

    bobs = await new_session(client, bob)
    assert (await turn(client, bob, bobs, "hi")).status_code == 429
    events = await stream(client, bob, bobs, "hi")
    assert [name for name, _ in events] == ["error"] and events[0][1]["limit"] == "spend"


async def test_one_users_daily_spend_does_not_stop_another(client, users):
    alice, bob = users
    app.state.limits = ceilings(user_daily_cost_limit_usd=1.0)
    await app.state.limits.record_cost(f"user:{alice}", 1.5)
    assert (await turn(client, alice, await new_session(client, alice), "hi")).status_code == 429
    assert (await turn(client, bob, await new_session(client, bob), "hi")).status_code == 200
