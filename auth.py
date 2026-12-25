"""
Login tokens and request checking for the Gem Kids Academy chatbot backend.

Keep in step with auth.py in gamified_quiz_backend: both backends use the
same AUTH_TOKEN_SECRET and issuer, so a token from either login works on both.

How it works
------------
* Every login endpoint adds an ``access_token`` to its response
  (see ``issue_token``). Websites send it back on each request as
  ``Authorization: Bearer <token>`` (or ``?access_token=<token>`` for links
  that open in a new tab, such as PDF downloads).
* ``AuthMiddleware`` checks that token on every request that is not in
  ``PUBLIC_PATHS``.

Rollout is controlled by two Railway variables, so nothing changes until
they are set:

AUTH_TOKEN_SECRET  A long random string. Without it no tokens are issued
                   and the middleware does nothing.
AUTH_MODE          ``off``     - do nothing.
                   ``log``     - (default) let every request through, but count
                                 requests that arrive without a valid token.
                                 See them at ``GET /auth/audit``.
                   ``enforce`` - reject requests without a valid token (401).

AUTH_MODE also covers whose details a login may open: see access_rules.py.

Switch to ``enforce`` only once ``/auth/audit`` shows no tokenless or not
allowed requests from the websites for a few days.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from typing import Optional

import jwt

TOKEN_ALGORITHM = "HS256"
# Shared by the main and chatbot backends, so one login works on both
# (set the same AUTH_TOKEN_SECRET on both Railway services).
TOKEN_ISSUER = "gemkids"

# Endpoints anyone may call without logging in.
PUBLIC_PATHS = {
    "/",
    "/auth/audit",
    # Opened by the outside monitor (see up_check.py)
    "/up",
    # Logins and one-time codes
    "/login-GemKidsAcademyChatbot",
    "/login",
    "/send-otp",
    "/verify-otp",
    # Shown before login
    "/chatbot-login-settings",
    "/welcome-quote",
    # Public demo chatbot on the Gem AI portal
    "/guest-chatbot",
    # Says only whether the Google voice is set up
    "/api/read-aloud/status",
}


def _secret() -> Optional[str]:
    secret = os.getenv("AUTH_TOKEN_SECRET", "").strip()
    return secret or None


def auth_mode() -> str:
    if not _secret():
        return "off"
    mode = os.getenv("AUTH_MODE", "log").strip().lower()
    return mode if mode in {"off", "log", "enforce"} else "log"


def _ttl_seconds() -> int:
    try:
        hours = int(os.getenv("AUTH_TOKEN_TTL_HOURS", "720"))  # 30 days
    except ValueError:
        hours = 720
    return max(hours, 1) * 3600


def issue_token(
    kind: str,
    subject,
    role: Optional[str] = None,
    center_code: Optional[str] = None,
) -> Optional[str]:
    """Create a signed login token.

    kind:    who logged in: "admin", "teacher", "student", "parent", "guest".
    subject: their id (username, student_id, email or contact).
    Returns None when AUTH_TOKEN_SECRET is not set, so login responses
    simply carry ``"access_token": null`` until the rollout starts.
    """
    secret = _secret()
    if not secret:
        return None
    now = int(time.time())
    claims = {
        "iss": TOKEN_ISSUER,
        "iat": now,
        "exp": now + _ttl_seconds(),
        "kind": kind,
        "sub": str(subject),
    }
    if role:
        claims["role"] = role
    if center_code:
        claims["center_code"] = center_code
    return jwt.encode(claims, secret, algorithm=TOKEN_ALGORITHM)


def decode_token(token: Optional[str]) -> Optional[dict]:
    """Return the token's claims, or None if it is missing, forged or expired."""
    secret = _secret()
    if not secret or not token:
        return None
    try:
        return jwt.decode(
            token,
            secret,
            algorithms=[TOKEN_ALGORITHM],
            issuer=TOKEN_ISSUER,
        )
    except jwt.PyJWTError:
        return None


def _token_from_scope(scope) -> Optional[str]:
    for name, value in scope.get("headers") or []:
        if name == b"authorization":
            text = value.decode("latin-1").strip()
            if text.lower().startswith("bearer "):
                return text[7:].strip() or None
    query = scope.get("query_string", b"").decode("latin-1")
    for part in query.split("&"):
        if part.startswith("access_token="):
            from urllib.parse import unquote

            return unquote(part[len("access_token="):]) or None
    return None


def request_claims(request) -> Optional[dict]:
    """The login claims a request carries, or None without a valid login."""
    return decode_token(_token_from_scope(request.scope))


def is_public(path: str) -> bool:
    if path in PUBLIC_PATHS:
        return True
    # Trailing-slash variants of the public paths.
    return path.rstrip("/") in PUBLIC_PATHS


# Counts of requests that arrived without a valid token, by "METHOD path".
# Holds endpoint names only, never personal data.
_audit_lock = threading.Lock()
_audit_counts: Counter = Counter()
_audit_started = time.time()
# Counts of requests for something that isn't the login's own (access_rules.py),
# by "METHOD endpoint", kind of login and reason. Never personal data.
_not_allowed_counts: Counter = Counter()


def _record_missing(method: str, path: str) -> None:
    with _audit_lock:
        _audit_counts[f"{method} {path}"] += 1


def record_not_allowed(endpoint: str, kind: Optional[str], reason: str) -> None:
    with _audit_lock:
        _not_allowed_counts[(endpoint, kind, reason)] += 1


def audit_report() -> dict:
    with _audit_lock:
        rows = _audit_counts.most_common()
        not_allowed = _not_allowed_counts.most_common()
    return {
        "mode": auth_mode(),
        "since_unix": int(_audit_started),
        "tokenless_requests": [{"endpoint": k, "count": v} for k, v in rows],
        "not_allowed_requests": [
            {"endpoint": endpoint, "login": kind, "reason": reason, "count": count}
            for (endpoint, kind, reason), count in not_allowed
        ],
    }


class AuthMiddleware:
    """Plain ASGI middleware, so streaming and background tasks are untouched.

    Add it *before* CORSMiddleware in main.py, so that CORS stays the outer
    layer and a 401 still carries CORS headers the browser can read.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        mode = auth_mode()
        method = scope.get("method", "GET")
        path = scope.get("path", "")

        if path == "/auth/audit" and method == "GET":
            return await _send_json(send, 200, audit_report())

        if mode == "off" or method == "OPTIONS" or is_public(path):
            return await self.app(scope, receive, send)

        claims = decode_token(_token_from_scope(scope))
        if claims is not None:
            scope.setdefault("state", {})["auth"] = claims
            return await self.app(scope, receive, send)

        _record_missing(method, path)
        if mode == "enforce":
            return await _send_json(send, 401, {"detail": "Not authenticated"})
        return await self.app(scope, receive, send)


async def _send_json(send, status: int, body: dict) -> None:
    payload = json.dumps(body).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})
