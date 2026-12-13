"""The HTTP suite's fixtures: the real app, the real Deep Agents graph, real Mongo and Redis, and the fake
model from api_harness.py.

Every test gets its own throwaway Mongo database (dropped afterwards), a fresh agent folder in tmp_path
and unique user ids, so runs never see each other's sessions, locks or rate-limit counters.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any
from uuid import uuid4

import httpx
import pytest
from api_harness import HOURS, PERSONA, POLICY, FakeModel
from pymongo import MongoClient

from lantern.app import app
from lantern.config import settings


@pytest.fixture
def agent_dir(tmp_path):
    folder = tmp_path / "agent"
    (folder / "files").mkdir(parents=True)
    (folder / "AGENTS.md").write_text(PERSONA)
    (folder / "files" / "hours.txt").write_text(HOURS)
    (folder / "files" / "policy.md").write_text(POLICY)
    return folder


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture(params=["redis", "mongo"])
def test_settings(request, monkeypatch, agent_dir) -> Iterator[Any]:
    """Point the shared settings at a throwaway database and the tmp agent folder; drop the db after.

    Every API test runs twice: with REDIS_URL set, and without it, where the turn lock and the limit
    counters live in Mongo. Lantern must behave the same either way."""
    db = f"lantern_api_test_{uuid4().hex[:10]}"
    monkeypatch.setattr(settings, "mongo_db", db)
    monkeypatch.setattr(settings, "agent_dir", agent_dir)
    monkeypatch.setattr(settings, "api_key", "")
    redis_url = settings.redis_url or "redis://localhost:6379/0"
    monkeypatch.setattr(settings, "redis_url", redis_url if request.param == "redis" else "")
    monkeypatch.setattr(settings, "record_prompts", True)
    yield settings
    client = MongoClient(settings.mongo_url)
    client.drop_database(db)
    client.close()


@pytest.fixture
async def client(test_settings, model) -> AsyncIterator[httpx.AsyncClient]:
    """The app with its lifespan run, so the graph is built on the fake model."""
    app.state.model = model
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://lantern.test", timeout=30) as http:
                yield http
    finally:
        del app.state.model


@pytest.fixture
def users() -> tuple[str, str]:
    """Two unique callers, so Redis rate-limit counters never carry across runs."""
    suffix = uuid4().hex[:8]
    return f"alice-{suffix}", f"bob-{suffix}"


