"""Checks the model's lines in code, because a model can ignore what its prompt says.

A line survives only if it cites one of the passages found for this question and brings no link or
address of its own. This proves where a line points, not that the passage supports it: the evals
cover that.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .banned import banned_words_in
from .retrieval import Passage

_ADDRESS = re.compile(r"(?:https?://|www\.)[^\s<>\"'`)\]|]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.IGNORECASE)


@dataclass(frozen=True)
class Line:
    text: str
    source: str
    """The label of the passage it cites, `S1` to `S6`."""


def _addresses(text: str) -> set[str]:
    """The URLs and email addresses in `text`, without the punctuation that ends a sentence."""
    return {found.rstrip(".,;:!?*/") for found in _ADDRESS.findall(text)}


def verify(lines: Sequence[Line], passages: Sequence[Passage]) -> list[Line]:
    """The lines a visitor may see: not empty, with a real source, no invented link and no banned word."""
    by_label = {p.label: p.chunk for p in passages}
    kept = []
    for line in lines:
        text, chunk = line.text.strip(), by_label.get(line.source)
        if not text or chunk is None or banned_words_in(text):
            continue
        if _addresses(text) <= _addresses(f"{chunk.text}\n{chunk.url}"):
            kept.append(Line(text=text, source=line.source))
    return kept
