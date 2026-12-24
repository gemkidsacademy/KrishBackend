"""service_health.py: the checks each backend runs on itself. Keep this file
the same in gamified_quiz_backend and KrishBackend."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import service_health  # noqa: E402
from service_health import CRITICAL, OK, WARNING  # noqa: E402


def in_use(code, **environ):
    return {m["name"]: m["backup"] for m in service_health.models_in_use([("a.py", code)], environ)}


def test_finds_models_where_they_are_set():
    code = '''
MAIN_MODEL = "gpt-a"
BACKUP_MODEL = "gpt-b"
QUIZ_MODELS = ["gpt-c", "gpt-d"]
CHAT = os.getenv("CHAT_MODEL", "gpt-e")
model = os.getenv("CHAT_MODEL", "gpt-f")
create(model="text-embedding-3-large", voice="alloy")
# model="gpt-commented-out"
PRICES = {"gpt-only-a-price": 1}
if model == "gpt-compared": pass
'''
    assert in_use(code) == {
        "gpt-a": False, "gpt-b": True, "gpt-c": False, "gpt-d": False,
        "gpt-f": False, "text-embedding-3-large": False,
    }
    assert in_use(code, CHAT_MODEL="gpt-new")["gpt-new"] is False


def test_a_model_that_is_also_used_directly_is_not_a_backup():
    assert in_use('BACKUP_MODEL = "gpt-a"\nmodel="gpt-a"') == {"gpt-a": False}


def test_finds_the_models_this_backend_really_uses():
    sources = [("main.py", (ROOT / "main.py").read_text(encoding="utf-8"))]
    if (ROOT / "ai_models.py").exists():
        sources.append(("ai_models.py", (ROOT / "ai_models.py").read_text(encoding="utf-8")))
    models = service_health.models_in_use(sources, {})
    assert any(service_health.is_answer_model(m["name"]) and not m["backup"] for m in models)


class FakeOpenAI:
    def __init__(self, error=None):
        self.error, self.asked = error, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.models = SimpleNamespace(list=lambda: [SimpleNamespace(id="gpt-a")])

    def with_options(self, **_):
        return self

    def create(self, **request):
        self.asked.append(request["model"])
        if self.error:
            raise self.error


def openai_error(kind, code=None):
    error = type(kind, (Exception,), {})("the key sk-secret was refused")
    error.code = code
    return error


@pytest.mark.parametrize("error,status,words", [
    (None, OK, "answered"),
    (openai_error("RateLimitError", "insufficient_quota"), CRITICAL, "out of credit"),
    (openai_error("RateLimitError"), WARNING, "too many"),
    (openai_error("AuthenticationError"), CRITICAL, "key"),
    (openai_error("NotFoundError"), CRITICAL, "model"),
    (openai_error("APITimeoutError"), CRITICAL, "didn't answer"),
])
def test_openai_check_says_what_is_wrong(error, status, words):
    models = [{"name": "gpt-0", "backup": True}, {"name": "gpt-a", "backup": False}]
    client = FakeOpenAI(error)
    result = service_health.check_openai(client, models)
    assert client.asked == ["gpt-a"]
    assert result["status"] == status and words in result["detail"]
    assert "sk-secret" not in json.dumps(result)


def test_report_never_repeats_error_texts():
    def broken(*_, **__):
        raise RuntimeError("private-key-text")

    report = service_health.backend_report(
        FakeOpenAI(), SimpleNamespace(list_blobs=broken), "bucket")
    assert report["storage"]["status"] == CRITICAL
    assert "private-key-text" not in json.dumps(report)


def test_a_broken_check_does_not_stop_the_others():
    results = service_health.run_together({"bad": lambda: 1 / 0, "good": lambda: "fine"})
    assert results["good"] == "fine" and results["bad"]["status"] == WARNING
