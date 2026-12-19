"""Tests for auth.py. Run with:  pytest tests/test_auth.py"""
import importlib
import os
import sys
import time

import jwt
import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import auth  # noqa: E402

SECRET = "test-secret-please-change-0123456789abcdef"
ORIGIN = "https://exam.gemkidsacademy.com.au"


def make_client(monkeypatch, mode=None, secret=SECRET):
    if secret is None:
        monkeypatch.delenv("AUTH_TOKEN_SECRET", raising=False)
    else:
        monkeypatch.setenv("AUTH_TOKEN_SECRET", secret)
    if mode is None:
        monkeypatch.delenv("AUTH_MODE", raising=False)
    else:
        monkeypatch.setenv("AUTH_MODE", mode)
    importlib.reload(auth)

    app = FastAPI()
    app.add_middleware(auth.AuthMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[ORIGIN],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/students/by-center/{code}")
    def students(code: str):
        return {"ok": True}

    @app.post("/login-GemKidsAcademyChatbot")
    def login():
        return {"access_token": auth.issue_token("student", "S1", "STUDENT", "C1")}

    return TestClient(app)


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_no_secret_means_no_change(monkeypatch):
    client = make_client(monkeypatch, mode="enforce", secret=None)
    assert auth.auth_mode() == "off"
    assert client.get("/students/by-center/C1").status_code == 200
    assert client.post("/login-GemKidsAcademyChatbot").json() == {"access_token": None}


def test_log_mode_lets_everything_through_but_counts(monkeypatch):
    client = make_client(monkeypatch)  # default mode = log
    assert auth.auth_mode() == "log"
    assert client.get("/students/by-center/C1").status_code == 200
    report = client.get("/auth/audit").json()
    assert report["mode"] == "log"
    assert {"endpoint": "GET /students/by-center/C1", "count": 1} in report["tokenless_requests"]


def test_enforce_blocks_without_token(monkeypatch):
    client = make_client(monkeypatch, mode="enforce")
    r = client.get("/students/by-center/C1")
    assert r.status_code == 401
    assert r.json() == {"detail": "Not authenticated"}


def test_enforce_allows_token_from_login(monkeypatch):
    client = make_client(monkeypatch, mode="enforce")
    token = client.post("/login-GemKidsAcademyChatbot").json()["access_token"]
    assert token
    assert client.get("/students/by-center/C1", headers=bearer(token)).status_code == 200
    # Query-string form for links opened in a new tab.
    assert client.get(f"/students/by-center/C1?access_token={token}").status_code == 200


def test_enforce_rejects_forged_and_expired(monkeypatch):
    client = make_client(monkeypatch, mode="enforce")
    forged = jwt.encode({"iss": auth.TOKEN_ISSUER, "sub": "x", "exp": time.time() + 60}, "wrong", algorithm="HS256")
    assert client.get("/students/by-center/C1", headers=bearer(forged)).status_code == 401
    expired = jwt.encode({"iss": auth.TOKEN_ISSUER, "sub": "x", "exp": time.time() - 60}, SECRET, algorithm="HS256")
    assert client.get("/students/by-center/C1", headers=bearer(expired)).status_code == 401


def test_public_paths_and_preflight_stay_open(monkeypatch):
    client = make_client(monkeypatch, mode="enforce")
    assert client.post("/login-GemKidsAcademyChatbot").status_code == 200
    r = client.options(
        "/students/by-center/C1",
        headers={"Origin": ORIGIN, "Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": "authorization"},
    )
    assert r.status_code == 200


def test_401_carries_cors_headers(monkeypatch):
    client = make_client(monkeypatch, mode="enforce")
    r = client.get("/students/by-center/C1", headers={"Origin": ORIGIN})
    assert r.status_code == 401
    assert r.headers.get("access-control-allow-origin") == ORIGIN


@pytest.mark.parametrize("mode", ["off", "nonsense"])
def test_mode_values(monkeypatch, mode):
    make_client(monkeypatch, mode=mode)
    assert auth.auth_mode() == ("off" if mode == "off" else "log")
