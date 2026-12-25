"""
Whose details a login may open. The main backend has the same check, for its
own endpoints: access_rules.py in gamified_quiz_backend.

* Students and parents may only use FAMILY_ENDPOINTS, and only for themselves,
  their own children and their own chats.
* Admins and teachers may only use their own centre and its students.
* Super admins may use everything.

An endpoint that is not listed here is for staff only. So a new endpoint that a
student's or parent's page calls must be added to FAMILY_ENDPOINTS.

It follows AUTH_MODE (see auth.py): ``log`` lets every request through and
counts the ones that would be refused, by endpoint, at ``GET /auth/audit``;
``enforce`` answers them with 403.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func

from auth import auth_mode, is_public, record_not_allowed, request_claims

FAMILY_ENDPOINTS = {
    "GET /search",
    "POST /chatbot/audio",
    "GET /student-pdf",
    "GET /student-pdf-meta",
    "GET /student-pdf-page",
    "GET /student-pdf-search",
}


class NotAllowed(Exception):
    """The reason is counted, so it must not hold anyone's details."""


def _tidy(value: Any) -> str:
    return str(value).strip().lower()


def _named(fields: Iterable, name: str) -> set:
    return {_tidy(v) for n, v in fields if n == name and v is not None and _tidy(v)}


def _json_fields(value: Any) -> Iterable:
    """Every name and value in a JSON body, however deep."""
    if isinstance(value, dict):
        for name, inner in value.items():
            if isinstance(inner, (dict, list)):
                yield from _json_fields(inner)
            else:
                yield name, inner
    elif isinstance(value, list):
        for inner in value:
            yield from _json_fields(inner)


async def _request_fields(request: Request) -> list:
    """What the request asks for, as (name, value) pairs. Starlette keeps the
    body it has read, so the endpoint can still read it."""
    fields = list(request.path_params.items()) + list(request.query_params.multi_items())
    if request.method in ("GET", "HEAD"):
        return fields
    if request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        form = await request.form()
        return fields + [(k, v) for k, v in form.multi_items() if isinstance(v, str)]
    body = await request.body()
    if body:
        try:
            fields += _json_fields(json.loads(body))
        except (ValueError, RecursionError):
            pass  # not JSON, so there is nothing here for the endpoint either
    return fields


def own_students(db, claims, Student) -> list:
    """The active students of a signed-in family: the student, or a parent's children."""
    column = {"student": Student.student_id, "parent": Student.parent_email}.get(
        (claims or {}).get("kind"))
    if column is None:
        return []
    return db.query(Student).filter(
        func.lower(column) == _tidy(claims["sub"]), Student.is_active.is_(True)).all()


def chatting_student(db, claims, name: str, Student):
    """The student whose chat this is. A family's login says who they are; the
    page only sends a name, which two students may share."""
    mine = own_students(db, claims, Student)
    if mine:
        named = [student for student in mine if student.name == name]
        return (named or mine)[0] if named or len(mine) == 1 else None
    if (claims or {}).get("kind") in ("student", "parent") and auth_mode() == "enforce":
        return None
    found = db.query(Student).filter(Student.name == name, Student.is_active.is_(True))
    if (claims or {}).get("kind") in ("admin", "teacher") and claims.get("role") != "SUPER_ADMIN":
        found = found.filter(Student.center_code == claims.get("center_code"))
    return found.first()


def create_access_check(open_session: Callable, models: dict):
    """A dependency for the whole app. `models` holds main.py's names: the
    models are looked up on each request because they are defined later."""

    def check(claims: dict, endpoint: str, fields: list) -> None:
        kind, role = claims.get("kind"), claims.get("role")
        if kind == "admin" and role == "SUPER_ADMIN":
            return
        if kind == "service":
            if endpoint != "GET /health-report":
                raise NotAllowed("unknown login")
            return
        if kind not in ("student", "parent", "admin", "teacher"):
            raise NotAllowed("unknown login")

        family = kind in ("student", "parent")
        if family and endpoint not in FAMILY_ENDPOINTS:
            raise NotAllowed("staff only")

        Student = models["Student"]
        db = open_session()
        try:
            asked_for = _named(fields, "student_id")
            if endpoint == "POST /chatbot/audio":
                asked_for |= chat_owners(db, _named(fields, "message_id"))
            if family:
                mine = {_tidy(student.student_id) for student in own_students(db, claims, Student)}
                if not mine:
                    raise NotAllowed("no active student")
                if asked_for - mine:
                    raise NotAllowed("another student")
                return
            centres = _named(fields, "center_code")
            if asked_for:
                centres |= {_tidy(code) for (code,) in db.query(Student.center_code).filter(
                    func.lower(Student.student_id).in_(asked_for))}
            if centres - {_tidy(claims.get("center_code") or "")}:
                raise NotAllowed("another centre")
        finally:
            db.close()

    def chat_owners(db, message_ids: set) -> set:
        Message, Conversation = models["ChatbotMessage"], models["ChatbotConversation"]
        numbers = [int(value) for value in message_ids if value.isdigit()]
        rows = db.query(Conversation.student_id).join(
            Message, Message.conversation_id == Conversation.id,
        ).filter(Message.id.in_(numbers))
        return {_tidy(student_id) for (student_id,) in rows if student_id}

    async def access_check(request: Request) -> None:
        mode = auth_mode()
        if mode == "off" or is_public(request.url.path):
            return
        claims = request_claims(request)
        if claims is None:
            return  # AuthMiddleware has refused or counted it already
        endpoint = f"{request.method} {request.scope['route'].path}"
        try:
            fields = await _request_fields(request)
            await run_in_threadpool(check, claims, endpoint, fields)
        except NotAllowed as reason:
            record_not_allowed(endpoint, claims.get("kind"), str(reason))
            if mode == "enforce":
                raise HTTPException(status_code=403, detail="Your login can't open this")
        except Exception as error:
            if mode == "enforce":
                raise
            # While only counting, a fault here must not stop anyone.
            print(f"ACCESS CHECK: could not check {endpoint}: {type(error).__name__}")

    return access_check
