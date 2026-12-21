"""Words that must never reach the agent's corpus or answers. Same list and algorithm as
web/lib/content/banned.ts: sha256 of the normalized word, so the public repo never spells them out."""

import hashlib
import re
import unicodedata

BANNED_WORD_HASHES: frozenset[str] = frozenset(
    {
        "010a4e39b015b56834bb00257cec67ad1b7e0129d8ea5ad8e64be972999f5c29",
        "dec71e119211e30084c02711c642e43f8bedbfda33f88364f075c9788056d1a2",
        "b1e02be3143790353c8b445770acb1fb523f648cb7eec6900b22ede8d96569a2",
    }
)

_WORD = re.compile(r"[^\W_]+")


def normalize_word(word: str) -> str:
    """Lowercase, without diacritics: "Josić" -> "josic"."""
    decomposed = unicodedata.normalize("NFD", word)
    return "".join(ch for ch in decomposed if not unicodedata.category(ch).startswith("M")).lower()


def banned_words_in(text: str, banned: frozenset[str] = BANNED_WORD_HASHES) -> list[str]:
    """The banned words found in `text`, normalized, in order of first appearance."""
    found: dict[str, None] = {}
    for raw in _WORD.findall(text):
        word = normalize_word(raw)
        if hashlib.sha256(word.encode()).hexdigest() in banned:
            found[word] = None
    return list(found)
