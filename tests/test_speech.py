"""Read-aloud reads the answer itself, and never plays a reply to it."""
import base64
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import speech  # noqa: E402

TEXT = "Twelve hundreds is 12 × 100 = 1,200. What is half of it?"


def client(*transcripts):
    fake = mock.Mock()
    fake.chat.completions.create.side_effect = [
        t if isinstance(t, Exception) else mock.Mock(choices=[mock.Mock(message=mock.Mock(
            audio=mock.Mock(transcript=t, data=base64.b64encode(b"new").decode())))])
        for t in transcripts
    ]
    fake.audio.speech.create.return_value.read.return_value = b"old"
    return fake


def test_the_answer_is_read_as_an_mp3():
    fake = client("Twelve hundreds is 12 times 100 equals 1200. What is half of it?")
    assert speech.read_aloud(fake, TEXT) == b"new"
    sent = fake.chat.completions.create.call_args.kwargs
    assert sent["audio"]["format"] == "mp3"
    assert TEXT in sent["messages"][1]["content"]


def test_a_reply_to_the_text_is_not_played():
    fake = client("Half of it is six hundred! Great question.", TEXT)
    assert speech.read_aloud(fake, TEXT) == b"new"
    assert fake.chat.completions.create.call_count == 2


@pytest.mark.parametrize("problem", ["Sure, here you go!", "", RuntimeError()])
def test_the_older_voice_is_used_if_the_new_one_fails(problem):
    assert speech.read_aloud(client(problem, problem), TEXT) == b"old"


def test_an_error_is_raised_once_neither_works():
    fake = client(RuntimeError(), RuntimeError())
    fake.audio.speech.create.side_effect = RuntimeError("shut down")
    with pytest.raises(RuntimeError):
        speech.read_aloud(fake, TEXT)


def test_a_long_answer_cut_short_is_not_accepted():
    text = " ".join(f"word{i}" for i in range(400))
    assert not speech.was_read_out(text, " ".join(text.split()[:200]))
    assert speech.was_read_out(text, text.upper())
