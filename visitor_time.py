"""Today's date for a visitor of the public guest chatbot.

Guests aren't logged in, so their centre is unknown. The chat page sends the
time zone of the visitor's device (for example "America/Chicago"); Sydney is the
backup when it is missing or not a real time zone.
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

BACKUP_TIME_ZONE = "Australia/Sydney"


def visitor_zone(time_zone=None):
    try:
        return ZoneInfo(time_zone.strip())
    # Not text, unknown name, or a name that isn't a time zone file.
    except (AttributeError, KeyError, ValueError, OSError):
        return ZoneInfo(BACKUP_TIME_ZONE)


def visitor_now(time_zone=None, now=None):
    """Current time on the visitor's device. `now` (timezone-aware) is for tests."""
    return (now or datetime.now(timezone.utc)).astimezone(visitor_zone(time_zone))


def date_rule(now):
    """Goes next to the question. With the date only in the long instructions,
    the model sometimes said in December that January's camps were over."""
    return (
        f"Today's date is {now.strftime('%A %d %B %Y')}. Before saying a camp, course "
        "or event is upcoming or has passed, compare its month AND year with today's "
        f"date. For example, January {now.year + 1} is after {now.strftime('%B %Y')}, "
        "so it is still to come. Don't mention this check in the answer."
    )
