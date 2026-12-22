"""Finds the passages an answer may use: search by meaning and by words, merged into one ranking.

Vector search finds text that means the same as the question. Full-text search finds exact names,
such as a library or a command, which embeddings blur.
"""

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from pgvector import Vector

from .chunking import Chunk
from .llm import LLM

CANDIDATES = 20
"""How many passages each search contributes before the merge."""
PASSAGES = 6
RRF_K = 60
"""The usual constant for reciprocal rank fusion: it keeps one first place from outweighing the rest."""

_HIS_NAME = re.compile(
    r"(?<![\w-])(?:pavle\s+josi[cć]|pavle|josi[cć])(?P<owns>['\u2019]s)?(?![\w-])", re.IGNORECASE
)


class ModelMismatch(Exception):
    """The index was built by another embedding model, so distances to the question mean nothing."""


@dataclass(frozen=True)
class Passage:
    id: str
    chunk: Chunk
    label: str
    """`S1` to `S6`, best first: what the model cites."""


def rrf_merge(lists: Sequence[Sequence[str]], k: int = RRF_K, top: int = PASSAGES) -> list[str]:
    """Reciprocal rank fusion: each list gives its items 1 / (k + rank), and the sums are compared.

    Ranks are used instead of scores because the two searches score on scales that do not compare.
    """
    shares: dict[str, list[float]] = defaultdict(list)
    for ids in lists:
        for rank, item in enumerate(ids, start=1):
            shares[item].append(1 / (k + rank))
    # fsum does not depend on the order of its terms, and ties go to the smaller ID, so the result
    # is the same whichever list comes first.
    return sorted(shares, key=lambda item: (-math.fsum(shares[item]), item))[:top]


def without_name(question: str) -> str:
    """Pavle's name as "he" or "his"; the project name ask-pavle stays.

    Every passage is about him, so his name says nothing about which one to pick, yet it pulls both
    searches towards the passages that spell it out, above all those about ask-pavle.
    """
    return _HIS_NAME.sub(lambda name: "his" if name["owns"] else "he", question)


def by_meaning(conn: psycopg.Connection, version_id: int, vector: Sequence[float]) -> list[Chunk]:
    """The chunks closest to `vector`, by cosine distance.

    The materialized step compares every chunk of the version (about a hundred). Without it Postgres
    could use the vector index, which covers all versions: its nearest neighbours would mostly be
    copies from other versions, and with pgvector 0.8 too few would be left after the filter.
    """
    rows = conn.execute(
        "with version as materialized (select * from chunks where version_id = %s)"
        " select id, source, title, text, url from version order by embedding <=> %s, id limit %s",
        (version_id, Vector(list(vector)), CANDIDATES),
    ).fetchall()
    return [Chunk(*row) for row in rows]


def by_words(conn: psycopg.Connection, version_id: int, query: str) -> list[Chunk]:
    """The chunks that share words with `query`, best match first.

    websearch_to_tsquery accepts any text, but it asks for all of its words at once, and a whole
    question almost never has them all in one passage. So any word may match, and the rank decides.
    A rank of 0 means that only an excluded word ("-docker") let the chunk through.
    """
    rows = conn.execute(
        "with q as"
        " (select replace(websearch_to_tsquery('english', %s)::text, ' & ', ' | ')::tsquery as words),"
        " hits as (select c.*, ts_rank(tsv, words) as rank from chunks c, q"
        " where version_id = %s and tsv @@ words)"
        " select id, source, title, text, url from hits where rank > 0 order by rank desc, id limit %s",
        (query, version_id, CANDIDATES),
    ).fetchall()
    return [Chunk(*row) for row in rows]


def search(conn: psycopg.Connection, llm: LLM, version_id: int, query: str) -> list[Passage]:
    """The best passages for `query` in one version of the index, labelled `S1`, `S2`, …"""
    row = conn.execute("select embed_model from index_versions where id = %s", (version_id,)).fetchone()
    if row is None or row[0] != llm.embed_model:
        built_by = "nothing (it does not exist)" if row is None else row[0]
        raise ModelMismatch(f"version {version_id} was built by {built_by}, not by {llm.embed_model}")
    query = without_name(query)
    [vector] = llm.embed([query])
    found = [by_meaning(conn, version_id, vector), by_words(conn, version_id, query)]
    chunks = {c.id: c for part in found for c in part}
    merged = rrf_merge([[c.id for c in part] for part in found])
    return [Passage(id=i, chunk=chunks[i], label=f"S{n}") for n, i in enumerate(merged, start=1)]
