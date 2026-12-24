"""Every AI call uses a model OpenAI still runs, with settings it accepts."""
import ast
import asyncio
import json
import sys
from pathlib import Path

import httpx
import openai
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ai_models  # noqa: E402

ASK = {"messages": [{"role": "user", "content": "Hi"}], "temperature": 0.2}


class FakeOpenAI:
    """Runs the real OpenAI library against made-up replies."""

    def __init__(self, refuse=(), status=404):
        self.sent = []

        def handle(request):
            body = json.loads(request.content)
            self.sent.append(body)
            if body["model"] in refuse:
                return httpx.Response(status, json={"error": {"message": "no"}})
            return httpx.Response(200, json={
                "id": "1", "created": 1, "model": body["model"] + "-2026-01-31",
                "object": "chat.completion", "output": [],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": '```json\n{"a": 1}\n```'}}],
            })

        transport = httpx.MockTransport(handle)
        options = {"api_key": "test", "max_retries": 0}
        self.client = openai.OpenAI(http_client=httpx.Client(transport=transport), **options)
        self.async_client = openai.AsyncOpenAI(
            http_client=httpx.AsyncClient(transport=transport), **options)

    @property
    def models(self):
        return [body["model"] for body in self.sent]


def test_a_quick_call_turns_thinking_off_and_keeps_its_temperature():
    fake = FakeOpenAI()
    reply = ai_models.chat(fake.client, **ASK)
    assert fake.sent == [{**ASK, "model": "gpt-6-luna", "reasoning_effort": "none"}]
    assert ai_models.model_used(reply) == "gpt-6-luna"
    assert json.loads(ai_models.json_text(reply)) == {"a": 1}


def test_a_thinking_call_sends_no_temperature():
    fake = FakeOpenAI()
    ai_models.chat(fake.client, effort="low", **ASK)
    assert fake.sent[0]["reasoning_effort"] == "low"
    assert "temperature" not in fake.sent[0]


def test_the_responses_api_gets_its_own_form_of_effort():
    fake = FakeOpenAI()
    ai_models.respond(fake.client, input="Mark this", temperature=0.4, effort="low")
    assert fake.sent == [
        {"input": "Mark this", "model": "gpt-6-luna", "reasoning": {"effort": "low"}}]


@pytest.mark.parametrize("status", [400, 403, 404])
def test_the_backup_model_answers_if_the_new_one_is_refused(status):
    fake = FakeOpenAI(refuse=["gpt-6-luna"], status=status)
    ai_models.chat(fake.client, effort="low", **ASK)
    assert fake.models == ["gpt-6-luna", "gpt-5.6-luna"]
    assert fake.sent[1] == {
        "messages": ASK["messages"], "model": "gpt-5.6-luna", "reasoning_effort": "low"}


def test_async_calls_behave_the_same():
    fake = FakeOpenAI(refuse=["gpt-6-luna"])
    asyncio.run(ai_models.chat_async(fake.async_client, **ASK))
    assert fake.models == ["gpt-6-luna", "gpt-5.6-luna"]


def test_the_backup_model_is_sent_no_temperature():
    fake = FakeOpenAI(refuse=["gpt-6-luna"])
    ai_models.chat(fake.client, **ASK)
    assert "temperature" in fake.sent[0] and "temperature" not in fake.sent[1]
    assert fake.sent[1]["reasoning_effort"] == "none"


def test_a_retired_name_left_in_a_setting_does_not_stop_answers():
    fake = FakeOpenAI(refuse=["gpt-4.1-mini"])
    ai_models.chat(fake.client, model="gpt-4.1-mini", **ASK)
    assert fake.models == ["gpt-4.1-mini", "gpt-6-luna"]


def test_the_error_is_the_first_one_when_every_model_is_refused():
    fake = FakeOpenAI(refuse=["gpt-6-luna", "gpt-5.6-luna"])
    with pytest.raises(openai.NotFoundError):
        ai_models.chat(fake.client, **ASK)


def test_an_outage_is_not_retried_on_another_model():
    fake = FakeOpenAI(refuse=["gpt-6-luna"], status=500)
    with pytest.raises(openai.InternalServerError):
        ai_models.chat(fake.client, **ASK)
    assert fake.models == ["gpt-6-luna"]


@pytest.mark.parametrize("reply,expected", [
    ('{"a": 1}', '{"a": 1}'),
    ('```\n[]\n```', "[]"),
    ('  ```json\n{"a": "```"}\n```  ', '{"a": "```"}'),
    (None, ""),
])
def test_strip_code_fence(reply, expected):
    assert ai_models.strip_code_fence(reply) == expected


def test_no_call_in_main_names_its_own_model():
    """New AI calls must go through ai_models, so none is missed next time."""
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    found = set()
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(
                (".completions.create", ".responses.create", ".speech.create")
            ):
                found.add(function.name)
    assert not found
