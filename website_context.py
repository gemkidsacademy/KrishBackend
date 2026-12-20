"""Website knowledge for the guest chatbot.

The guest chatbot answers public questions ("where do you run classes?",
"when are the holiday camps?", "what is the address?") from the live
gemkidsacademy.com.au website, so answers stay correct whenever the website
is updated. Nothing has to be copied across by hand.

Sources, read through the WordPress REST API (public, read-only):
  * pages            - programs, holiday camps, contact, about, FAQs ...
  * gk_centre        - each centre's address, phone, hours, status, suburbs
  * gk_announcement  - current news ticker items (e.g. bootcamp bookings)

Optional shared document (env GUEST_EXTRA_CONTEXT_URL): a URL that returns
plain text, such as a Google Doc's export link
(https://docs.google.com/document/d/<id>/export?format=txt). The same Google
Doc can be added to the Claude website agent's project knowledge, so both
agents read one shared source.

The text is cached in memory (env WEBSITE_CONTEXT_TTL_SECONDS, default 6 h).
If the website can't be reached, the last good copy is kept.
"""

from __future__ import annotations

import html
import os
import re
import threading
import time

import requests

WEBSITE_BASE = os.getenv("WEBSITE_BASE_URL", "https://gemkidsacademy.com.au").rstrip("/")
EXTRA_CONTEXT_URL = os.getenv("GUEST_EXTRA_CONTEXT_URL", "").strip()
TTL_SECONDS = int(os.getenv("WEBSITE_CONTEXT_TTL_SECONDS", str(6 * 60 * 60)))
TIMEOUT = 15

# Pages that don't help answer parent questions, or are listing pages only.
SKIP_PAGE_SLUGS = {"blog", "privacy-policy", "terms", "share-a-student-win-ftmef"}

# Cap each page so one very long page can't crowd out the rest.
MAX_PAGE_CHARS = 6000
MAX_EXTRA_CHARS = 20000

_lock = threading.Lock()
_cache = {"text": "", "fetched_at": 0.0, "extra_chars": 0}


def html_to_text(raw: str) -> str:
    if not raw:
        return ""
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    t = re.sub(r"<br\s*/?>|</p>|</li>|</h[1-6]>|</div>", "\n", t, flags=re.I)
    t = re.sub(r"<li[^>]*>", "- ", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t)
    return t.strip()


def _get_all(rest_base: str, fields: str) -> list:
    items, page = [], 1
    while True:
        r = requests.get(
            f"{WEBSITE_BASE}/wp-json/wp/v2/{rest_base}",
            params={"per_page": 100, "page": page, "_fields": fields},
            timeout=TIMEOUT,
        )
        if r.status_code == 400 and page > 1:  # past the last page
            break
        r.raise_for_status()
        batch = r.json()
        items.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return items


def _absolute(url: str) -> str:
    return f"{WEBSITE_BASE}{url}" if url.startswith("/") else url


def _title(item: dict) -> str:
    return html_to_text((item.get("title") or {}).get("rendered", ""))


def _centres_text() -> str:
    centres = _get_all("gk_centre", "link,title,content,meta")
    lines = []
    for c in centres:
        m = c.get("meta") or {}
        status = m.get("gk_centre_status") or ""
        if status == "coming_soon":
            status_text = "Coming soon"
        elif m.get("gk_opening"):
            opening = m["gk_opening"].strip()
            status_text = opening if opening.lower().startswith("opening") else f"Opening {opening}"
        else:
            status_text = "Open"
        parts = [
            f"Centre: {_title(c)}",
            f"Status: {status_text}",
            f"Address: {m.get('gk_address') or 'not listed'}",
        ]
        if m.get("gk_state") or m.get("gk_country"):
            parts.append(f"Region: {', '.join(x for x in [m.get('gk_state'), m.get('gk_country')] if x)}")
        if m.get("gk_phone"):
            parts.append(f"Phone: {m['gk_phone']}")
        if m.get("gk_email"):
            parts.append(f"Email: {m['gk_email']}")
        if m.get("gk_hours"):
            parts.append(f"Hours: {html_to_text(m['gk_hours'])}")
        if m.get("gk_suburbs"):
            parts.append(f"Nearby suburbs served: {m['gk_suburbs']}")
        if m.get("gk_trial_url"):
            parts.append(f"Book a free assessment: {_absolute(m['gk_trial_url'])}")
        parts.append(f"Page: {c.get('link', '')}")
        desc = html_to_text((c.get("content") or {}).get("rendered", ""))
        if desc:
            parts.append(desc[:MAX_PAGE_CHARS])
        if m.get("gk_faqs"):
            parts.append("FAQs: " + html_to_text(m["gk_faqs"])[:MAX_PAGE_CHARS])
        lines.append("\n".join(parts))
    return "\n\n".join(lines)


def _announcements_text() -> str:
    items = _get_all("gk_announcement", "title,content,link")
    out = []
    for a in items:
        body = html_to_text((a.get("content") or {}).get("rendered", ""))
        out.append(f"- {_title(a)}" + (f": {body}" if body else ""))
    return "\n".join(out)


def _pages_text() -> str:
    pages = _get_all("pages", "slug,link,title,content")
    out = []
    for p in pages:
        if p.get("slug") in SKIP_PAGE_SLUGS:
            continue
        body = html_to_text((p.get("content") or {}).get("rendered", ""))
        if not body:
            continue
        out.append(f"### {_title(p)} ({p.get('link', '')})\n{body[:MAX_PAGE_CHARS]}")
    return "\n\n".join(out)


def _extra_text() -> str:
    if not EXTRA_CONTEXT_URL:
        return ""
    r = requests.get(EXTRA_CONTEXT_URL, timeout=TIMEOUT)
    r.raise_for_status()
    if "accounts.google.com" in r.url or "ServiceLogin" in r.text[:5000]:
        raise RuntimeError(
            "shared document needs a sign-in; share it as 'Anyone with the link can view'"
        )
    text = r.text
    if "<html" in text[:500].lower():
        text = html_to_text(text)
    text = text.strip()[:MAX_EXTRA_CHARS]
    _cache["extra_chars"] = len(text)
    _cache["extra_preview"] = text[:120]
    return text


def build_website_context() -> str:
    sections = []
    for name, fn in (
        ("CENTRES (addresses and contact details)", _centres_text),
        ("CURRENT ANNOUNCEMENTS", _announcements_text),
        ("WEBSITE PAGES", _pages_text),
        ("SHARED NOTES (from the shared website-agent document)", _extra_text),
    ):
        try:
            body = fn()
        except Exception as e:  # one failing source shouldn't drop the others
            print(f"[WEBSITE CONTEXT] {name} failed: {type(e).__name__}: {e}")
            body = ""
        if body:
            sections.append(f"## {name}\n{body}")
    return "\n\n".join(sections)


def get_website_context(force: bool = False) -> str:
    """Return cached website text, refreshing it when older than the TTL."""
    now = time.time()
    if not force and _cache["text"] and now - _cache["fetched_at"] < TTL_SECONDS:
        return _cache["text"]
    with _lock:
        if not force and _cache["text"] and time.time() - _cache["fetched_at"] < TTL_SECONDS:
            return _cache["text"]
        try:
            text = build_website_context()
        except Exception as e:
            print(f"[WEBSITE CONTEXT] refresh failed: {e}")
            text = ""
        if text:
            _cache["text"] = text
            _cache["fetched_at"] = time.time()
            print(f"[WEBSITE CONTEXT] refreshed, {len(text)} characters")
        elif _cache["text"]:
            # Keep the last good copy but retry in 10 minutes, not 6 hours.
            _cache["fetched_at"] = time.time() - TTL_SECONDS + 600
        return _cache["text"]


def cache_info() -> dict:
    return {
        "characters": len(_cache["text"]),
        "fetched_at": _cache["fetched_at"],
        "age_seconds": int(time.time() - _cache["fetched_at"]) if _cache["fetched_at"] else None,
        "ttl_seconds": TTL_SECONDS,
        "extra_document_configured": bool(EXTRA_CONTEXT_URL),
        "extra_document_characters": _cache.get("extra_chars", 0),
        "extra_document_preview": _cache.get("extra_preview", ""),
    }
