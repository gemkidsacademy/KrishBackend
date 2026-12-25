"""Limits on the emailed login codes, so that a code can't be guessed.

A code stops working after a few wrong tries, and only so many codes can be
asked for in an hour without logging in. The person can still ask for a new code and use it.
"""

import threading
import time

from fastapi import HTTPException

WRONG_TRIES_PER_CODE = 5
CODES_PER_HOUR = 10

_lock = threading.Lock()
_codes_sent = {}


def allow_new_code(address: str) -> None:
    """Counts a request for a code, and refuses it when there were too many."""
    now = time.time()
    with _lock:
        for other in [a for a, times in _codes_sent.items() if times[-1] < now - 3600]:
            del _codes_sent[other]
        recent = [t for t in _codes_sent.get(address, []) if t > now - 3600]
        if len(recent) >= CODES_PER_HOUR:
            raise HTTPException(
                status_code=429,
                detail="Too many codes were asked for. Please try again in an hour.",
            )
        _codes_sent[address] = recent + [now]


def check_code(store: dict, address: str, typed) -> None:
    """Raises an error unless this is the code that was sent to the address."""
    # One at a time, so that many guesses at once can't slip past the count.
    with _lock:
        record = store.get(address)
        if not record:
            raise HTTPException(status_code=400, detail="OTP not sent")
        if time.time() > record["expiry"]:
            store.pop(address, None)
            raise HTTPException(status_code=400, detail="OTP expired")
        if str(typed).strip() == str(record["otp"]):
            _codes_sent.pop(address, None)  # it was the person themselves
            return
        record["wrong_tries"] = record.get("wrong_tries", 0) + 1
        if record["wrong_tries"] >= WRONG_TRIES_PER_CODE:
            store.pop(address, None)
            raise HTTPException(
                status_code=401,
                detail="Too many wrong tries. Please ask for a new code.",
            )
        raise HTTPException(status_code=401, detail="Invalid OTP")


def forget_codes_sent() -> None:
    """For tests."""
    with _lock:
        _codes_sent.clear()
