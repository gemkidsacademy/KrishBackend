"""GET /up: a tiny public page for an outside monitor such as UptimeRobot.

It answers 200 only if this server is running and its database replies, and
503 if the database doesn't. It calls no AI or other service and says nothing
about what went wrong. Keep this file the same in gamified_quiz_backend and
KrishBackend.
"""
import threading
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse

REMEMBER = 20  # seconds; however often the page is opened, the database isn't


def database_answers(engine):
    # Twice, because the first try can pick up a connection that a database
    # restart has already closed.
    for _ in range(2):
        try:
            with engine.connect() as connection:
                connection.exec_driver_sql("SELECT 1")
            return True
        except Exception as error:
            print(f"[UP] the database didn't answer: {type(error).__name__}")
    return False


def create_router(engine, clock=time.monotonic):
    router = APIRouter()
    lock = threading.Lock()
    last = {"at": None, "ok": False}

    # Monitors ask with HEAD, browsers with GET.
    @router.api_route("/up", methods=["GET", "HEAD"], include_in_schema=False)
    def up():
        with lock:
            if last["at"] is None or clock() - last["at"] >= REMEMBER:
                last["ok"] = database_answers(engine)
                last["at"] = clock()
            ok = last["ok"]
        return JSONResponse({"status": "ok" if ok else "database not answering"},
                            status_code=200 if ok else 503,
                            headers={"Cache-Control": "no-store"})

    return router
