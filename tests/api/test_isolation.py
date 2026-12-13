"""A session belongs to its creator: to anyone else it does not exist, on every route."""

import pytest
from api_harness import as_user, new_session, turn


@pytest.fixture
async def alices_session(client, users):
    """Alice's session with one finished turn, and that turn's run id."""
    alice, _ = users
    session_id = await new_session(client, alice)
    response = await turn(client, alice, session_id, "hello from alice")
    assert response.status_code == 200, response.text
    return session_id, response.json()["run_id"]


@pytest.mark.parametrize("method, path, body", [
    ("GET", "/sessions/{id}", None),
    ("PATCH", "/sessions/{id}", {"title": "mine now"}),
    ("DELETE", "/sessions/{id}", None),
    ("POST", "/sessions/{id}/turns", {"message": "hi"}),
    ("POST", "/sessions/{id}/turns/stream", {"message": "hi"}),
    ("GET", "/sessions/{id}/runs", None),
])
async def test_another_user_gets_404_on_every_session_route(client, users, model, alices_session,
                                                             method, path, body):
    alice, bob = users
    session_id, _ = alices_session
    calls_before = len(model.calls)

    response = await client.request(method, path.format(id=session_id), json=body, headers=as_user(bob))

    assert response.status_code == 404, response.text
    assert len(model.calls) == calls_before   # bob's turn never reached the model
    # ...and alice's session is untouched by the attempt.
    mine = (await client.get(f"/sessions/{session_id}", headers=as_user(alice))).json()
    assert mine["title"] != "mine now"
    assert [m["content"] for m in mine["messages"] if m["role"] == "human"] == ["hello from alice"]


async def test_another_users_session_looks_like_one_that_does_not_exist(client, users, alices_session):
    _, bob = users
    session_id, _ = alices_session
    theirs = await client.get(f"/sessions/{session_id}", headers=as_user(bob))
    missing = await client.get("/sessions/does-not-exist", headers=as_user(bob))
    assert theirs.status_code == missing.status_code == 404
    assert theirs.json() == missing.json()


async def test_another_users_run_is_404(client, users, alices_session):
    alice, bob = users
    _, run_id = alices_session
    assert (await client.get(f"/runs/{run_id}", headers=as_user(alice))).status_code == 200
    assert (await client.get(f"/runs/{run_id}", headers=as_user(bob))).status_code == 404


async def test_listing_shows_only_the_callers_sessions(client, users, alices_session):
    alice, bob = users
    alices_id, _ = alices_session
    bobs_id = await new_session(client, bob)
    await turn(client, bob, bobs_id, "hello from bob")

    def ids(response):
        assert response.status_code == 200, response.text
        return {s["session_id"] for s in response.json()["sessions"]}

    assert ids(await client.get("/sessions", headers=as_user(alice))) == {alices_id}
    assert ids(await client.get("/sessions", headers=as_user(bob))) == {bobs_id}


async def test_the_owner_can_rename_list_runs_and_delete(client, users, alices_session):
    alice, _ = users
    session_id, run_id = alices_session
    renamed = await client.patch(f"/sessions/{session_id}", json={"title": "  Opening hours  "},
                                 headers=as_user(alice))
    assert renamed.json() == {"session_id": session_id, "title": "Opening hours"}
    runs = (await client.get(f"/sessions/{session_id}/runs", headers=as_user(alice))).json()["runs"]
    assert [r["run_id"] for r in runs] == [run_id]

    assert (await client.delete(f"/sessions/{session_id}", headers=as_user(alice))).status_code == 204
    assert (await client.get(f"/sessions/{session_id}", headers=as_user(alice))).status_code == 404
    assert (await client.get(f"/runs/{run_id}", headers=as_user(alice))).status_code == 404


@pytest.mark.parametrize("headers", [{}, {"X-User-Id": ""}, {"X-User-Id": "   "}])
async def test_missing_user_id_is_400(client, headers):
    assert (await client.post("/sessions", headers=headers)).status_code == 400
    assert (await client.get("/sessions", headers=headers)).status_code == 400


async def test_with_an_api_key_set_a_missing_or_wrong_bearer_is_401(client, users, monkeypatch, test_settings):
    alice, _ = users
    monkeypatch.setattr(test_settings, "api_key", "s3cret-test-key")

    for auth in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "s3cret-test-key-but-longer"},
                 {"Authorization": "Basic s3cret-test-key"}, {"Authorization": "s3cret-test-key"}):
        response = await client.post("/sessions", headers={**as_user(alice), **auth})
        assert response.status_code == 401, (auth, response.text)
        assert response.headers["www-authenticate"] == "Bearer"

    ok = await client.post("/sessions", headers={**as_user(alice), "Authorization": "Bearer s3cret-test-key"})
    assert ok.status_code == 201
    # The key proves the caller, not the user: X-User-Id is still required.
    no_user = await client.get("/sessions", headers={"Authorization": "Bearer s3cret-test-key"})
    assert no_user.status_code == 400
    # /healthz stays open.
    assert (await client.get("/healthz")).status_code == 200


async def test_a_user_named_anonymous_lists_their_own_sessions(client):
    """Regression: "anonymous" once meant "sessions with no user" to the listing, so a caller with that
    X-User-Id saw none of their own."""
    session_id = await new_session(client, "anonymous")
    listed = (await client.get("/sessions", headers=as_user("anonymous"))).json()["sessions"]
    assert [s["session_id"] for s in listed] == [session_id]


async def test_paging_through_sessions_never_crosses_users(client, users):
    alice, bob = users
    alices = {await new_session(client, alice) for _ in range(3)}
    bobs = await new_session(client, bob)

    seen, cursor = [], None
    while True:
        params = {"limit": 1, **({"cursor": cursor} if cursor else {})}
        page = (await client.get("/sessions", params=params, headers=as_user(alice))).json()
        seen += [s["session_id"] for s in page["sessions"]]
        if not (cursor := page["next_cursor"]):
            break
    assert sorted(seen) == sorted(alices)

    # A cursor from alice's listing gets bob only bob's sessions.
    first = (await client.get("/sessions", params={"limit": 1}, headers=as_user(alice))).json()
    with_her_cursor = await client.get("/sessions", params={"cursor": first["next_cursor"]}, headers=as_user(bob))
    assert {s["session_id"] for s in with_her_cursor.json()["sessions"]} <= {bobs}


async def test_healthz_names_the_lock_backend_in_use(client, test_settings):
    """Mongo stands in for redis when REDIS_URL is empty; the lock and the limits always agree."""
    body = (await client.get("/healthz")).json()
    assert body["ok"] is True and body["turn_lock"] == body["limits"]
    if not test_settings.redis_url:
        assert body["turn_lock"] == "mongo"
    else:   # redis when it is running here, and Mongo standing in when it is not
        assert body["turn_lock"] in ("redis", "mongo")
