"""What a request must pass before it costs anything: the right origin, a usable question, a limit.

Limits count per visitor, but no IP address is stored: a visitor is a hash with a key that changes
every day, so yesterday's counters cannot be linked to today's.
"""

import hashlib
import hmac
import unicodedata
from datetime import date
from urllib.parse import urlsplit


def visitor_key(ip: str, user_agent: str, day: date, secret: str) -> str:
    salt = hmac.new(secret.encode(), day.isoformat().encode(), hashlib.sha256).hexdigest()
    return hashlib.sha256(f"{ip}|{user_agent}|{salt}".encode()).hexdigest()


def check_origin(origin: str | None, host: str | None) -> bool:
    """Whether the page that sent the request is on the host it was sent to.

    Browsers always set Origin on a POST. This keeps other sites from spending the daily questions;
    a script can send any header, so the limits have to stop those.
    """
    if not origin or not host:
        return False
    parts = urlsplit(origin)
    return parts.scheme in ("http", "https") and parts.netloc.lower() == host.lower()


def clean_question(text: str) -> str:
    """One line of visible text. Raises ValueError if nothing is left.

    Format characters (zero-width, bidirectional, tags) go too: they can hide text from a reader that
    a model still reads.
    """
    spaced = "".join(" " if ch.isspace() else ch for ch in text)
    visible = "".join(ch for ch in spaced if unicodedata.category(ch) not in ("Cc", "Cf"))
    cleaned = " ".join(visible.split())
    if not cleaned:
        raise ValueError("the question has no text")
    return cleaned
