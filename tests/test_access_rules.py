"""Whose details each login may open (access_rules.py), and the limits on
login codes (login_codes.py), on the real app with made-up families."""
from unittest import mock

import pytest

SECRET = "test-secret-please-change-0123456789abcdef"
AMY, BEN, MIA = "SYD_amy", "SYD_ben", "MEL_mia"


def parent_of(student_id):
    return f"parent.{student_id.lower()}@example.com"


@pytest.fixture
def client(main):
    from fastapi.testclient import TestClient

    return TestClient(main.app)


@pytest.fixture
def db(main):
    session = main.SessionLocal()
    for model in (main.ChatbotMessage, main.ChatbotConversation, main.Student):
        session.query(model).delete()
    for number, student_id in enumerate((AMY, BEN, MIA), start=1):
        code = student_id[:3]
        session.add(main.Student(
            id=str(number), student_id=student_id, password="x", name=f"{student_id} Name",
            parent_email=parent_of(student_id), class_name="selective", student_year="Year 5",
            center_code=code, center_name=f"{code} centre",
        ))
    session.commit()
    main.otp_store.clear()
    main.login_codes.forget_codes_sent()
    yield session
    session.close()


@pytest.fixture(params=["log", "enforce"])
def mode(request, monkeypatch):
    return set_mode(monkeypatch, request.param)


def set_mode(monkeypatch, value):
    import auth

    monkeypatch.setenv("AUTH_TOKEN_SECRET", SECRET)
    monkeypatch.setenv("AUTH_MODE", value)
    auth._not_allowed_counts.clear()
    return value


def login(kind, subject, role=None, center_code=None):
    import auth

    return {"Authorization": f"Bearer {auth.issue_token(kind, subject, role, center_code)}"}


def families():
    return [login("student", AMY, "STUDENT", "SYD"), login("parent", parent_of(AMY), "PARENT", "SYD")]


def refused(response):
    return response.status_code == 403


def test_a_family_opens_its_own_booklets_only(main, client, db, mode):
    with mock.patch.object(main, "get_allowed_pdfs_for_student", return_value=None) as booklets:
        for headers in families():
            for student_id in (AMY, BEN):
                response = client.get(
                    "/student-pdf-meta", params={"student_id": student_id, "file_id": "1"},
                    headers=headers)
                assert refused(response) is (mode == "enforce" and student_id == BEN)
    asked_for = {call.kwargs.get("student_id") or call.args[0] for call in booklets.call_args_list}
    assert asked_for == ({AMY} if mode == "enforce" else {AMY, BEN})


def test_a_family_hears_its_own_chats_only(main, client, db, mode):
    chat = main.get_or_create_chatbot_conversation(
        db, "chat-of-ben", db.query(main.Student).filter_by(student_id=BEN).one())
    message = main.ChatbotMessage(conversation_id=chat.id, role="assistant", message_text="Hello")
    db.add(message)
    db.commit()
    with mock.patch.object(main.speech, "read_aloud", return_value=b"sound"):
        for headers, may_hear in [
            (families()[0], False), (families()[1], False),
            (login("student", BEN, "STUDENT", "SYD"), True),
        ]:
            response = client.post(
                "/chatbot/audio", json={"message_id": message.id}, headers=headers)
            assert refused(response) is (mode == "enforce" and not may_hear)


def test_the_login_says_whose_chat_it_is(main, db, mode):
    """Two students may share a name."""
    from access_rules import chatting_student

    ben = db.query(main.Student).filter_by(student_id=BEN).one()
    ben.name = f"{AMY} Name"
    db.commit()

    def chatting(kind, subject, name=f"{AMY} Name", **claims):
        found = chatting_student(db, {"kind": kind, "sub": subject, **claims}, name, main.Student)
        return found and found.student_id

    assert chatting("student", AMY) == AMY
    assert chatting("student", BEN) == BEN
    assert chatting("parent", parent_of(BEN).upper()) == BEN
    # The page's name is only used to choose between a parent's own children.
    assert chatting("student", BEN, name=f"{MIA} Name") == BEN
    ben.parent_email = parent_of(AMY)
    ben.name = "Ben"
    db.commit()
    assert chatting("parent", parent_of(AMY), name="Ben") == BEN
    assert chatting("parent", parent_of(AMY), name=f"{MIA} Name") is None
    assert chatting("teacher", "t", name=f"{MIA} Name", center_code="SYD") is None


def test_someone_elses_chat_cannot_be_continued(main, client, db, mode):
    main.get_or_create_chatbot_conversation(
        db, "chat-of-ben", db.query(main.Student).filter_by(student_id=BEN).one())
    response = client.get("/search", headers=families()[0], params={
        "query": "hello", "reasoning": "simple", "user_id": f"{AMY} Name",
        "conversation_uuid": "chat-of-ben"})
    assert refused(response)
    assert db.query(main.ChatbotMessage).count() == 0


def test_staff_pages_are_for_staff_of_the_centre(client, db, mode):
    chats = "/admin/chatbot/conversations"
    boss = login("admin", "boss", "SUPER_ADMIN", "SYD")
    staff = [login("admin", "a", "CENTER_ADMIN", "SYD"), login("teacher", "t", "TEACHER", "SYD")]
    for headers in families():
        assert refused(client.get(
            chats, params={"center_code": "SYD"}, headers=headers)) is (mode == "enforce")
    for headers in staff:
        assert client.get(chats, params={"center_code": "SYD"}, headers=headers).status_code == 200
        assert refused(client.get(
            chats, params={"center_code": "MEL"}, headers=headers)) is (mode == "enforce")
    assert client.get(chats, params={"center_code": "MEL"}, headers=boss).status_code == 200


def test_logging_mode_counts_without_anyones_details(client, db, monkeypatch):
    set_mode(monkeypatch, "log")
    client.get("/admin/chatbot/conversations", params={"center_code": "SYD"}, headers=families()[0])
    assert client.get("/auth/audit").json()["not_allowed_requests"] == [{
        "endpoint": "GET /admin/chatbot/conversations", "login": "student",
        "reason": "staff only", "count": 1,
    }]


def test_the_listed_endpoints_exist(main):
    import access_rules

    exists = {f"{m} {r.path}" for r in main.app.routes for m in getattr(r, "methods", None) or ()}
    assert access_rules.FAMILY_ENDPOINTS <= exists


def test_a_code_stops_working_after_a_few_wrong_tries(main, client, db, mode, capsys):
    email = parent_of(AMY)

    def new_code():
        with mock.patch.object(main, "send_otp_email"), \
                mock.patch.object(main, "generate_otp", return_value=123456):
            assert client.post("/send-otp", json={"email": email}).status_code == 200

    def enter(code):
        return client.post("/verify-otp", json={"email": email, "otp": code}).status_code

    new_code()
    assert [enter(str(200000 + n)) for n in range(5)] == [401] * 5
    assert enter("123456") == 400
    new_code()
    assert enter("123456") == 200
    assert "123456" not in capsys.readouterr().out


def test_inactive_students_and_their_parents_cannot_log_in(main, client, db, mode):
    from access_rules import chatting_student

    before = families()
    db.query(main.Student).filter_by(student_id=AMY).update({"is_active": False})
    db.commit()
    with mock.patch.object(main, "send_otp_email") as send:
        assert client.post("/send-otp", json={"email": parent_of(AMY)}).status_code == 404
    send.assert_not_called()
    response = client.post(
        "/login-GemKidsAcademyChatbot", json={"student_id": AMY, "password": "x"})
    assert (response.status_code, response.json()["detail"]) == (401, main.NO_LONGER_ACTIVE)
    # A login from before no longer opens the chat.
    assert chatting_student(
        db, {"kind": "student", "sub": AMY}, f"{AMY} Name", main.Student) is None
    for headers in before:
        response = client.get(
            "/student-pdf-search", params={"student_id": AMY, "file_id": "1", "query": "x"},
            headers=headers)
        assert refused(response) is (mode == "enforce")


def test_a_parent_with_another_active_child_still_logs_in(main, client, db, mode):
    email = parent_of(AMY)
    db.query(main.Student).filter_by(student_id=AMY).update({"is_active": False})
    db.query(main.Student).filter_by(student_id=BEN).update({"parent_email": email})
    db.commit()
    with mock.patch.object(main, "send_otp_email"), \
            mock.patch.object(main, "generate_otp", return_value=123456):
        assert client.post("/send-otp", json={"email": email}).status_code == 200
    assert client.post("/verify-otp", json={"email": email, "otp": "123456"}).status_code == 200
