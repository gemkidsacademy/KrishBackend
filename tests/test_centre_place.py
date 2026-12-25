"""Chatbot answers fit the country and state of the student's own centre."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from centre_place import centre_codes, centre_place  # noqa: E402


@pytest.mark.parametrize("time_zone,address,expected", [
    ("Australia/Sydney", "G05/320 Annangrove Road, Rouse Hill NSW 2155", ("Australia", "New South Wales")),
    ("Australia/Melbourne", "3 Scanlan Street, Bentleigh East VIC 3165", ("Australia", "Victoria")),
    # Time zone left at the default: the address still gives the right state.
    ("Australia/Sydney", "3 Scanlan Street, Bentleigh East, Victoria", ("Australia", "Victoria")),
    ("Australia/Sydney", "12 Victoria Road, Parramatta NSW 2150", ("Australia", "New South Wales")),
    ("Australia/Melbourne", None, ("Australia", "Victoria")),
    ("America/Chicago", "Site #203, 13113 Main St, Frisco, TX 75035", ("United States", "Texas")),
    ("America/Chicago", "1 Virginia Pkwy, McKinney, texas", ("United States", "Texas")),
    ("America/Los_Angeles", "1 Pike St, Seattle, WA 98101", ("United States", "Washington")),
    # Central time covers many states, so none is guessed.
    ("America/Chicago", "13113 Main St", ("United States", "")),
    ("Pacific/Auckland", "1 Queen St", ("New Zealand", "")),
])
def test_place_of_a_centre(time_zone, address, expected):
    assert centre_place(time_zone, address) == expected


@pytest.mark.parametrize("time_zone", [None, "", "Not/AZone"])
def test_an_unknown_time_zone_gives_no_place(time_zone):
    assert centre_place(time_zone, "Frisco, TX 75035") is None


def test_every_answer_prompt_uses_the_centres_place():
    source = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "country, region = place_for_centre(db, student.center_code)" in source
    assert source.count("located in {country} {region}. Use the spelling and units used there.") == 3
    assert "{country} {state}" not in source


@pytest.mark.parametrize("time_zone,address,expected", [
    ("Australia/Sydney", "Marsden Park NSW 2765", ("AU", "NSW")),
    ("Australia/Sydney", "Bentleigh East, Victoria", ("AU", "VIC")),
    ("Australia/Perth", None, ("AU", "WA")),
    ("America/Chicago", "Frisco, TX 75035", ("US", "TX")),
    ("America/Chicago", "13113 Main St", ("US", "")),
    ("Pacific/Auckland", "1 Queen St", ("NZ", "")),
    (None, "Frisco, TX 75035", None),
])
def test_short_codes_of_a_centre(time_zone, address, expected):
    assert centre_codes(time_zone, address) == expected
