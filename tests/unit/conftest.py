"""Shared fixtures for the unit tests.

These run against real Mongo and real Redis, so the persistence and locking
paths are exercised for real, but no model is ever called.

The Mongo database is a dedicated one, named here rather than read from
settings: settings.mongo_db may point at a real database (yours, or one shared
with other services), which the test run must never drop.
"""

from __future__ import annotations

import socket
from urllib.parse import urlparse

import pytest
from pymongo import MongoClient

from lantern.config import settings

TEST_DB = "lantern_unit_test"
REDIS_URL = settings.redis_url or "redis://localhost:6379/0"


def _redis_reachable() -> bool:
    """Redis is optional for the suite: a fresh clone without it should skip
    the redis-backed tests, not fail them."""
    parsed = urlparse(REDIS_URL)
    try:
        with socket.create_connection(
            (parsed.hostname or "localhost", parsed.port or 6379), timeout=0.5
        ):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def mongo() -> MongoClient:
    client = MongoClient(settings.mongo_url, connectTimeoutMS=10_000)
    client.admin.command("ping")  # fail loudly if mongo isn't up
    # Dropped at the start as well as the end, so an interrupted run can't leave
    # records behind that the next run trips over.
    client.drop_database(TEST_DB)
    yield client
    client.drop_database(TEST_DB)
    client.close()


@pytest.fixture
def db_name() -> str:
    return TEST_DB


@pytest.fixture(scope="session")
def redis_url() -> str:
    if not _redis_reachable():
        pytest.skip("redis not reachable")
    return REDIS_URL
