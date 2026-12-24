"""Read-aloud reads the answer itself, and never plays a reply to it."""
import base64
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import speech  # noqa: E402

TEXT = "Twelve hundreds is 12 × 100 = 1,200. What is half of it?"


def google(status=200, body=None):
    if body is None:
        body = {"audioContent": base64.b64encode(b"G").decode()} if status == 200 else {
            "error": {"status": "PERMISSION_DENIED", "details": [{"reason": "SERVICE_DISABLED"}]}}
    session = mock.Mock()
    session.post.return_value = session.get.return_value = mock.Mock(
        status_code=status, json=mock.Mock(return_value=body))
    return session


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
    assert speech.read_aloud(google(403), fake, TEXT) == b"new"
    sent = fake.chat.completions.create.call_args.kwargs
    assert sent["audio"]["format"] == "mp3"
    assert TEXT in sent["messages"][1]["content"]


def test_a_reply_to_the_text_is_not_played():
    fake = client("Half of it is six hundred! Great question.", TEXT)
    assert speech.read_aloud(google(403), fake, TEXT) == b"new"
    assert fake.chat.completions.create.call_count == 2


@pytest.mark.parametrize("problem", ["Sure, here you go!", "", RuntimeError()])
def test_the_older_voice_is_used_if_the_new_one_fails(problem):
    assert speech.read_aloud(google(403), client(problem, problem), TEXT) == b"old"


def test_an_error_is_raised_once_neither_works():
    fake = client(RuntimeError(), RuntimeError())
    fake.audio.speech.create.side_effect = RuntimeError("shut down")
    with pytest.raises(RuntimeError):
        speech.read_aloud(google(403), fake, TEXT)


def test_a_long_answer_cut_short_is_not_accepted():
    text = " ".join(f"word{i}" for i in range(400))
    assert not speech.was_read_out(text, " ".join(text.split()[:200]))
    assert speech.was_read_out(text, text.upper())


def test_google_reads_the_answer_and_openai_is_not_used():
    voice, fake = google(), client()
    assert speech.read_aloud(voice, fake, TEXT) == b"G"
    sent = voice.post.call_args.kwargs["json"]
    assert sent["input"] == {"text": TEXT}
    assert sent["voice"] == {"languageCode": "en-AU", "name": "en-AU-Chirp3-HD-Aoede"}
    assert sent["audioConfig"] == {"audioEncoding": "MP3"}
    fake.chat.completions.create.assert_not_called()


def test_a_long_answer_is_sent_in_parts_and_joined():
    voice = google()
    text = "Twelve × 100 = 1,200. " * 500
    audio = speech.read_aloud(voice, client(), text)
    parts = [call.kwargs["json"]["input"]["text"] for call in voice.post.call_args_list]
    assert len(parts) > 1 and audio == b"G" * len(parts)
    assert " ".join(parts) == text.strip()


@pytest.mark.parametrize("text", [
    "No full stop at all " * 600, "x" * 12000, "数学" * 4000, "One.\nTwo\n\nThree? 1.5 is", "é" * 9000,
])
def test_every_part_fits_googles_limit_and_no_text_is_lost(text):
    parts = speech._split(text)
    assert all(part and len(part.encode()) <= 5000 for part in parts)
    assert "".join("".join(parts).split()) == "".join(text.split())


def test_openai_reads_if_google_is_unreachable():
    voice = google()
    voice.post.side_effect = TimeoutError("quotes the answer")
    assert speech.read_aloud(voice, client(TEXT), TEXT) == b"new"


def test_status_says_when_the_google_api_is_turned_off():
    assert speech.google_status(google(403)) == {"ready": False, "problem": "SERVICE_DISABLED"}
    voices = ["en-AU-Chirp3-HD-Aoede", "en-US-Chirp3-HD-Aoede"]
    ready = google(body={"voices": [{"name": name} for name in voices]})
    assert speech.google_status(ready) == {"ready": True, "voices": voices}
    one = google(body={"voices": [{"name": voices[0]}]})
    assert speech.google_status(one)["voices"] == voices[1:]
    assert speech.google_status(google(body={"voices": []}))["problem"] == "voice not found"
    assert speech.google_status(google(502, body=[]))["problem"] == "HTTP 502"


@pytest.mark.parametrize("time_zone,accent", [
    ("America/Chicago", "en-US"),  # Dallas
    ("Australia/Sydney", "en-AU"),
    ("Australia/Melbourne", "en-AU"),
    (None, "en-AU"),
])
def test_the_accent_follows_the_centre(time_zone, accent):
    voice = google()
    speech.read_aloud(voice, client(), TEXT, speech.accent_for(time_zone))
    assert voice.post.call_args.kwargs["json"]["voice"] == {
        "languageCode": accent, "name": f"{accent}-Chirp3-HD-Aoede"}
