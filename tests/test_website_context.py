"""Tests for website_context.py (no network). Run with:  pytest tests/test_website_context.py"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import website_context as wc  # noqa: E402


class FakeResponse:
    url = "https://docs.example/export?format=txt"

    def __init__(self, data, status=200, text=""):
        self._data, self.status_code, self.text = data, status, text

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            err = RuntimeError(f"HTTP {self.status_code}")
            err.response = self  # like requests.HTTPError
            raise err


PAGES = [
    {"slug": "contact", "link": "https://x/contact/", "title": {"rendered": "Contact"},
     "content": {"rendered": "<p>Phone 1300 515 664</p><script>bad()</script>"}},
    {"slug": "terms", "link": "https://x/terms/", "title": {"rendered": "Terms"},
     "content": {"rendered": "<p>Legal text</p>"}},
]
CENTRES = [
    {"link": "https://x/centres/rouse-hill/", "title": {"rendered": "Rouse Hill"},
     "content": {"rendered": ""},
     "meta": {"gk_centre_status": "open", "gk_address": "G05/320 Annangrove Road, Rouse Hill NSW 2155",
              "gk_trial_url": "/contact/?centre=Rouse%20Hill", "gk_opening": ""}},
    {"link": "https://x/centres/bentleigh-east/", "title": {"rendered": "Bentleigh East"},
     "content": {"rendered": ""},
     "meta": {"gk_address": "3 Scanlan Street", "gk_opening": "Opening Term 1, 2027"}},
]
ANNOUNCEMENTS = [{"title": {"rendered": "Bootcamps &amp; camps open"}, "content": {"rendered": ""}}]


def fake_get(url, params=None, timeout=None, headers=None):
    if url.endswith("/pages"):
        return FakeResponse(PAGES)
    if url.endswith("/gk_centre"):
        return FakeResponse(CENTRES)
    if url.endswith("/gk_announcement"):
        return FakeResponse(ANNOUNCEMENTS)
    return FakeResponse(None, 404)


@pytest.fixture(autouse=True)
def reset_cache(monkeypatch):
    wc._cache.clear()
    wc._cache.update(text="", fetched_at=0.0)
    monkeypatch.setattr(wc, "EXTRA_CONTEXT_URL", "")
    yield


def test_builds_centres_pages_and_announcements(monkeypatch):
    monkeypatch.setattr(wc.requests, "get", fake_get)
    text = wc.get_website_context()
    assert "G05/320 Annangrove Road, Rouse Hill NSW 2155" in text
    assert "https://gemkidsacademy.com.au/contact/?centre=Rouse%20Hill" in text
    assert "Status: Opening Term 1, 2027" in text
    assert "Bootcamps & camps open" in text
    assert "Phone 1300 515 664" in text
    assert "bad()" not in text          # scripts stripped
    assert "Legal text" not in text     # skipped page


def test_uses_cache_then_keeps_last_good_copy_on_failure(monkeypatch):
    calls = []

    def counting_get(*a, **k):
        calls.append(1)
        return fake_get(*a, **k)

    monkeypatch.setattr(wc.requests, "get", counting_get)
    first = wc.get_website_context()
    n = len(calls)
    assert wc.get_website_context() == first and len(calls) == n  # cached

    def broken_get(*a, **k):
        raise ConnectionError("site down")

    monkeypatch.setattr(wc.requests, "get", broken_get)
    assert wc.get_website_context(force=True) == first


def test_extra_shared_document(monkeypatch):
    def get_with_doc(url, params=None, timeout=None, headers=None):
        if url == "https://docs.example/export?format=txt":
            return FakeResponse(None, text="Parking is free behind the centre.")
        return fake_get(url, params, timeout, headers)

    monkeypatch.setattr(wc, "EXTRA_CONTEXT_URL", "https://docs.example/export?format=txt")
    monkeypatch.setattr(wc.requests, "get", get_with_doc)
    assert "Parking is free behind the centre." in wc.get_website_context()


def test_shared_document_behind_sign_in_is_skipped(monkeypatch):
    class Login(FakeResponse):
        url = "https://accounts.google.com/ServiceLogin?continue=..."

    def get_login(url, params=None, timeout=None, headers=None):
        if url.startswith("https://docs.example"):
            return Login(None, text="<html>Sign in</html>")
        return fake_get(url, params, timeout, headers)

    monkeypatch.setattr(wc, "EXTRA_CONTEXT_URL", "https://docs.example/export?format=txt")
    monkeypatch.setattr(wc.requests, "get", get_login)
    text = wc.get_website_context()
    assert "SHARED NOTES" not in text and "Rouse Hill" in text


def test_website_down_after_restart_uses_snapshot_not_doc_alone(monkeypatch, tmp_path):
    snap = tmp_path / "snap.txt"
    snap.write_text("## CENTRES\nCentre: Rouse Hill (snapshot)", encoding="utf-8")
    monkeypatch.setattr(wc, "SNAPSHOT_PATH", str(snap))

    def site_down(url, params=None, timeout=None, headers=None):
        if url.startswith("https://docs.example"):
            return FakeResponse(None, text="Bring a water bottle.")
        return FakeResponse(None, 502)

    monkeypatch.setattr(wc, "EXTRA_CONTEXT_URL", "https://docs.example/export?format=txt")
    monkeypatch.setattr(wc.requests, "get", site_down)
    text = wc.get_website_context()
    assert "Rouse Hill (snapshot)" in text and "Bring a water bottle." in text
    info = wc.cache_info()
    assert info["website_source"] == "snapshot"
    assert any("HTTP 502" in e for e in info["errors"])
