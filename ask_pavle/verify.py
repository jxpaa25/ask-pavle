"""Checks the model's lines in code, because a model can ignore what its prompt says.

A line survives only if it cites one of the passages found for this question and every link, address,
number and name it can be checked for is in that passage. This does not prove that the passage supports
the line: the evals cover that.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .banned import banned_words_in
from .retrieval import Passage

_ADDRESS = re.compile(r"(?:https?://|www\.)[^\s<>\"'`)\]|]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.IGNORECASE)

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[^\W\d_]+")
_PASSAGE = re.compile(r"\bpassages?\b", re.IGNORECASE)
_ALWAYS_KNOWN = {"Josić"}


@dataclass(frozen=True)
class Line:
    text: str
    source: str
    """The label of the passage it cites, `S1` to `S6`."""


def addresses(text: str) -> set[str]:
    """The URLs and email addresses in `text`, without the punctuation that ends a sentence."""
    return {found.rstrip(".,;:!?*/") for found in _ADDRESS.findall(text)}


def _facts(text: str) -> set[str]:
    """What a line can only have copied: addresses, numbers and names with letters outside ASCII.

    Models sometimes misspell names such as "Končar", and a wrong name looks as sure as a right one.
    The word "passage" counts too. In a line that did not copy it, the model is talking about its own
    input, as in "The passages do not mention Kafka", and no source says that.
    """
    numbers = {found.replace(",", "") for found in _NUMBER.findall(text)}
    names = {word for word in _WORD.findall(text) if not word.isascii()}
    about_input = {"passage"} if _PASSAGE.search(text) else set()
    return addresses(text) | numbers | names | about_input


def verify(lines: Sequence[Line], passages: Sequence[Passage]) -> list[Line]:
    """The lines a visitor may see: not empty, with a real source, no invented facts and no banned word."""
    by_label = {p.label: p.chunk for p in passages}
    kept = []
    for line in lines:
        text, chunk = line.text.strip(), by_label.get(line.source)
        if not text or chunk is None or banned_words_in(text):
            continue
        if _facts(text) <= _facts(f"{chunk.title}\n{chunk.text}\n{chunk.url}") | _ALWAYS_KNOWN:
            kept.append(Line(text=text, source=line.source))
    return kept
