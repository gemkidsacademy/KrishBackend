"""The guest chatbot must not tell the model yesterday's date.

The server runs in UTC, a day behind Sydney until late morning."""
import re
from pathlib import Path

SOURCE = (Path(__file__).resolve().parent.parent / "main.py").read_text(encoding="utf-8")


def test_guest_prompt_uses_academy_time_for_today():
    line = re.search(r"^- Today's date.*$", SOURCE, re.M).group(0)
    assert "australia_now()" in line
    assert "utcnow" not in line
