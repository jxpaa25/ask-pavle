from datetime import date

import pytest

from ask_pavle.guard import check_origin, clean_question, visitor_key

DAY = date(2026, 12, 22)


def test_the_visitor_key_changes_with_every_part() -> None:
    key = visitor_key("203.0.113.7", "Firefox", DAY, "secret")
    assert key == visitor_key("203.0.113.7", "Firefox", DAY, "secret")
    others = {
        visitor_key("203.0.113.8", "Firefox", DAY, "secret"),
        visitor_key("203.0.113.7", "Chrome", DAY, "secret"),
        visitor_key("203.0.113.7", "Firefox", date(2026, 12, 23), "secret"),
        visitor_key("203.0.113.7", "Firefox", DAY, "other"),
    }
    assert len(others | {key}) == 5
    assert len(key) == 64


@pytest.mark.parametrize(
    ("origin", "host", "allowed"),
    [
        ("https://pavlejosic.dev", "pavlejosic.dev", True),
        ("http://localhost:3000", "localhost:3000", True),
        ("https://PavleJosic.dev", "pavlejosic.dev", True),
        ("https://evil.example", "pavlejosic.dev", False),
        ("https://pavlejosic.dev.evil.example", "pavlejosic.dev", False),
        ("https://pavlejosic.dev@evil.example", "pavlejosic.dev", False),
        ("http://localhost:4000", "localhost:3000", False),
        ("null", "pavlejosic.dev", False),
        ("", "", False),
        (None, "pavlejosic.dev", False),
        ("https://pavlejosic.dev", None, False),
    ],
)
def test_only_the_site_itself_may_ask(origin: str | None, host: str | None, allowed: bool) -> None:
    assert check_origin(origin, host) is allowed


def test_a_question_loses_control_and_invisible_characters() -> None:
    assert clean_question("  What is\r\n\tNNCraft?\x00 ") == "What is NNCraft?"
    # Zero-width, bidirectional and tag characters can hide instructions from a reader.
    assert clean_question("What​ is ‮NNCraft\U000e0041?") == "What is NNCraft?"


@pytest.mark.parametrize("text", ["", "   ", "\n\t", "\x00\x01", "​​"])
def test_a_question_without_text_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        clean_question(text)
