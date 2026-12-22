import re

import pytest

from ask_pavle.banned import BANNED_WORD_HASHES, banned_words_in, normalize_word
from ask_pavle.config import IN_SITE_REPO, REPO_ROOT


@pytest.mark.skipif(not IN_SITE_REPO, reason="compares with the site's banned.ts, in its private repo")
def test_banned_hashes_match_web() -> None:
    source = (REPO_ROOT / "web" / "lib" / "content" / "banned.ts").read_text(encoding="utf-8")
    block = source.split("BANNED_WORD_HASHES", 1)[1].split("]);", 1)[0]
    web_hashes = set(re.findall(r'"([0-9a-f]{64})"', block))
    assert web_hashes, "no hashes found in banned.ts"
    assert web_hashes == BANNED_WORD_HASHES


def test_normalize_word_matches_web() -> None:
    assert normalize_word("Josić") == "josic"
    assert normalize_word("KONČAR") == "koncar"


def test_banned_words_in_finds_hashed_words() -> None:
    import hashlib

    fake = frozenset({hashlib.sha256(b"forbidden").hexdigest()})
    assert banned_words_in("A Forbidden word, then fine words.", fake) == ["forbidden"]
    assert banned_words_in("nothing here", fake) == []
