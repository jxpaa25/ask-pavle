import hashlib

import pytest

from ask_pavle import verify as verify_module
from ask_pavle.banned import banned_words_in
from ask_pavle.chunking import make_chunk
from ask_pavle.retrieval import Passage
from ask_pavle.verify import Line, verify

REPO = make_chunk(
    "project:net",
    "Net: overview",
    "Source code: https://github.com/someone/net. Contact: me@example.com, or see (https://example.com/docs/).",
    "/projects/net",
)
README = make_chunk(
    "readme:net@aaaaaaa#Install",
    "net README: Install",
    "Run it.",
    "https://github.com/someone/net/blob/abc/README.md",
)
PASSAGES = [Passage(id=REPO.id, chunk=REPO, label="S1"), Passage(id=README.id, chunk=README, label="S2")]


def kept(text: str, source: str = "S1") -> bool:
    return verify([Line(text=text, source=source)], PASSAGES) != []


def test_a_cited_line_is_kept_and_trimmed() -> None:
    assert verify([Line(" It is a library. ", "S1")], PASSAGES) == [Line("It is a library.", "S1")]


def test_uncited_line_dropped() -> None:
    lines = [Line("Cited.", "S2"), Line("Not cited.", "")]
    assert verify(lines, PASSAGES) == [Line("Cited.", "S2")]


@pytest.mark.parametrize("source", ["S3", "s1", "S1, S2", "project:net", REPO.id])
def test_unknown_source_dropped(source: str) -> None:
    assert not kept("It is a library.", source)


@pytest.mark.parametrize("text", ["", "  \n "])
def test_empty_line_dropped(text: str) -> None:
    assert not kept(text)


@pytest.mark.parametrize(
    "text",
    [
        "See https://evil.example/login.",
        "See www.evil.example for more.",
        "See [the code](https://github.com/someone/other).",
        # The start of a real URL is a different page.
        "See https://github.com/someone",
        "Write to someone-else@example.com.",
    ],
)
def test_invented_url_dropped(text: str) -> None:
    assert not kept(text)


@pytest.mark.parametrize(
    "text",
    [
        "The code is at https://github.com/someone/net.",
        "Docs (https://example.com/docs) are public.",
        "Write to me@example.com.",
        "It uses @PreAuthorize and Next.js.",
    ],
)
def test_a_url_from_the_cited_passage_is_kept(text: str) -> None:
    assert kept(text)


def test_a_url_must_come_from_the_passage_the_line_cites() -> None:
    assert kept("See https://github.com/someone/net/blob/abc/README.md", "S2")
    assert not kept("See https://github.com/someone/net/blob/abc/README.md", "S1")


SCHOOL = make_chunk(
    "cv:education/school",
    "Education: IT",
    "School “Rade Končar” (2019 to 2023), 2,000 pupils, 0.3% fee.",
    "/cv",
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("He went to Rade Končar from 2019 to 2023.", True),
        ("Pavle Josić paid a fee of 0.3%.", True),
        ("It had 2000 pupils.", True),
        ("He went to Rade Koštar.", False),
        ("He finished in 2024.", False),
        ("The fee was 3%.", False),
    ],
)
def test_numbers_and_names_must_be_in_the_cited_passage(text: str, expected: bool) -> None:
    passages = [Passage(id=SCHOOL.id, chunk=SCHOOL, label="S1")]
    assert bool(verify([Line(text, "S1")], passages)) is expected


def test_a_line_about_the_passages_themselves_is_dropped() -> None:
    about = make_chunk("project:a", "A: Design", "It merges two lists into six passages.", "/projects/a")
    passages = [*PASSAGES, Passage(id=about.id, chunk=about, label="S3")]
    assert verify([Line("The passages do not mention Kafka.", "S1")], passages) == []
    assert verify([Line("It answers from six passages.", "S3")], passages) != []


def test_a_banned_word_never_reaches_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    banned = frozenset({hashlib.sha256(b"forbidden").hexdigest()})
    monkeypatch.setattr(verify_module, "banned_words_in", lambda text: banned_words_in(text, banned))
    assert not kept("No passage mentions Forbidden.")
    assert kept("It is a library.")
