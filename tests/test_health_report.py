"""GET /health-report answers only the main backend. main.py needs live
services to start, so this reads the endpoint out of it."""
import ast
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import auth  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-please-change-0123456789abcdef")
    importlib.reload(auth)
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "health_report"]
    app = FastAPI()
    exec(compile(ast.Module(body=found, type_ignores=[]), "main.py", "exec"), {
        "app": app, "Request": Request, "HTTPException": HTTPException,
        "request_claims": auth.request_claims, "openai_client": None, "gcs_client": None,
        "gcs_bucket_name": "",
        "service_health": SimpleNamespace(backend_report=lambda *_: {"models": []}),
    })
    return TestClient(app)


def ask(client, token):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.get("/health-report", headers=headers).status_code


def test_only_the_main_backend_may_ask(client):
    assert ask(client, auth.issue_token("service", "health-dashboard")) == 200
    assert ask(client, None) == 401
    for kind in ("admin", "teacher", "student", "parent", "guest"):
        assert ask(client, auth.issue_token(kind, "health-dashboard", "SUPER_ADMIN")) == 401
