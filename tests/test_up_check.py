"""The page an outside monitor opens to see that the server and database work."""
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auth  # noqa: E402
import up_check  # noqa: E402


class Database:
    """Fails as many times as `failures` says."""
    failures = 0
    asked = 0

    def connect(self):
        self.asked += 1
        if self.failures:
            self.failures -= 1
            raise ConnectionError("postgresql://user:secret@host")
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def exec_driver_sql(self, statement):
        assert statement == "SELECT 1"


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-that-is-long-enough-1234")
    monkeypatch.setenv("AUTH_MODE", "enforce")
    database, now = Database(), [100.0]
    app = FastAPI()
    app.add_middleware(auth.AuthMiddleware)
    app.include_router(up_check.create_router(database, clock=lambda: now[0]))
    return TestClient(app), database, now


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_answers_without_a_login(world, method):
    assert world[0].request(method, "/up").status_code == 200


def test_says_when_the_database_is_down_and_back(world):
    client, database, now = world
    database.failures = 2
    answer = client.get("/up")
    assert answer.status_code == 503 and "secret" not in answer.text
    now[0] += up_check.REMEMBER
    assert client.get("/up").status_code == 200


def test_one_stale_connection_is_not_an_outage(world):
    client, database, _ = world
    database.failures = 1
    assert client.get("/up").status_code == 200


def test_many_visits_ask_the_database_once(world):
    client, database, _ = world
    for _ in range(5):
        client.get("/up")
    assert database.asked == 1
