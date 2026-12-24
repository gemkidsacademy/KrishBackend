"""Live regression tests for the guest chatbot.

These call the real deployed chatbot (and so cost a few cents of OpenAI use
per full run), so they only run when asked:

    RUN_LIVE_TESTS=1 pytest tests/regression -v

Point them at another server with CHATBOT_BASE_URL (default: production).
Cases live in guest_chatbot_cases.py.
"""
import datetime
import os
import sys

import pytest
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guest_chatbot_cases import CASES  # noqa: E402

BASE_URL = os.getenv("CHATBOT_BASE_URL", "https://krishbackend-production-9603.up.railway.app").rstrip("/")
FALLBACK_START = "I don't have that information yet"

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="live tests call the deployed chatbot; set RUN_LIVE_TESTS=1",
)


def _norm(s: str) -> str:
    return " ".join(s.lower().replace("\u2019", "'").split())


def ask(question: str) -> dict:
    r = requests.post(
        f"{BASE_URL}/guest-chatbot",
        json={"query": question, "context": []},
        timeout=120,
    )
    assert r.status_code == 200, f"HTTP {r.status_code}: {r.text[:300]}"
    data = r.json()
    assert data.get("snippet"), f"empty answer: {data}"
    return data


def test_website_and_shared_doc_loaded():
    info = requests.post(f"{BASE_URL}/api/website-context/refresh", timeout=120).json()
    assert info.get("website_source") == "live", f"website not read live: {info}"
    assert info.get("characters", 0) > 20000, f"website text too short: {info}"
    if info.get("extra_document_configured"):
        assert info.get("extra_document_characters", 0) > 0, f"shared doc empty: {info}"


def test_answers_come_from_a_current_model():
    """OpenAI switches the gpt-4 models off on 14 January 2027. An older name
    here means the current model was refused and the backup answered."""
    model = ask("Which centres do you have?")["model"]
    assert not model.startswith("gpt-4"), f"answered by {model}"


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_guest_answer(case):
    until = case.get("valid_until")
    if until and datetime.date.today() > datetime.date.fromisoformat(until):
        pytest.skip(f"case expired on {until}; update or remove it")

    for _ in range(case.get("repeat", 1)):
        check(case)


def check(case):
    data = ask(case["question"])
    answer = data["snippet"]
    a = _norm(answer)
    where = f"\nQ: {case['question']}\nA: {answer}\nmodel: {data.get('model')}"

    if case.get("fallback"):
        assert a.startswith(_norm(FALLBACK_START)), "expected the 'please call us' reply" + where
    for text in case.get("all_of", []):
        assert _norm(text) in a, f"missing {text!r}" + where
    if case.get("any_of"):
        assert any(_norm(t) in a for t in case["any_of"]), f"none of {case['any_of']!r}" + where
    for text in case.get("none_of", []):
        assert _norm(text) not in a, f"must not say {text!r}" + where


def test_read_aloud_uses_the_google_voice():
    """If not ready, OpenAI reads instead, at a much higher price. The problem
    SERVICE_DISABLED means the Text-to-Speech API is off in Google Cloud."""
    status = requests.get(f"{BASE_URL}/api/read-aloud/status", timeout=60).json()
    assert status.get("ready"), status
