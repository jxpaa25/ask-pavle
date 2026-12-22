from itertools import permutations

import psycopg
import pytest
from fakes import FakeLLM

from ask_pavle.chunking import Chunk, make_chunk
from ask_pavle.retrieval import (
    CANDIDATES,
    ModelMismatch,
    by_meaning,
    by_words,
    rrf_merge,
    search,
    without_name,
)
from ask_pavle.store import create_version, insert_chunks


def test_rrf_prefers_items_in_both_lists() -> None:
    assert rrf_merge([["a", "b", "c"], ["c", "a", "d"]])[:2] == ["a", "c"]


def test_rrf_is_stable_on_ties() -> None:
    lists = [["a", "b", "c"], ["b", "a", "d"], ["e", "c", "a"]]
    assert len({tuple(rrf_merge(list(order))) for order in permutations(lists)}) == 1
    assert rrf_merge([["b"], ["a"]]) == rrf_merge([["a"], ["b"]]) == ["a", "b"]


def test_rrf_keeps_the_best_few() -> None:
    assert rrf_merge([list("abcdefgh")]) == list("abcdef")
    assert rrf_merge([[], []]) == []


FILLER = [
    make_chunk(f"project:filler#{i}", f"Filler: {i}", f"Section {i} is about gardening.", "/projects/filler")
    for i in range(30)
]
ACTION = make_chunk(
    "project:helper#Architecture",
    "Helper: Architecture",
    "The approved step runs through helper-action on the server.",
    "/projects/helper",
)
OPTIMIZERS = make_chunk(
    "project:net#Built", "Net: What I built", "Adam, RMSprop and other optimizers.", "/projects/net"
)


def index(db: psycopg.Connection, chunks: list[Chunk], llm: FakeLLM | None = None) -> int:
    llm = llm or FakeLLM()
    version = create_version(db, content_sha="x", embed_model=llm.embed_model, chunk_count=len(chunks))
    insert_chunks(db, version, chunks, llm.embed([c.text for c in chunks]))
    return version


@pytest.mark.db
def test_exact_token_found_by_fts(db: psycopg.Connection) -> None:
    # The fake vectors say nothing about meaning, so only full-text search can find the token.
    version = index(db, [*FILLER, ACTION])
    assert ACTION in [p.chunk for p in search(db, FakeLLM(), version, "helper-action")]


@pytest.mark.db
def test_a_question_matches_passages_that_hold_only_some_of_its_words(db: psycopg.Connection) -> None:
    version = index(db, [*FILLER, OPTIMIZERS])
    found = search(db, FakeLLM(), version, "Which optimizers does the network library implement?")
    assert OPTIMIZERS in [p.chunk for p in found]


@pytest.mark.db
def test_an_excluded_word_does_not_match_everything_else(db: psycopg.Connection) -> None:
    version = index(db, [*FILLER, OPTIMIZERS])
    assert [c.id for c in by_words(db, version, "optimizers -docker")] == [OPTIMIZERS.id]


@pytest.mark.parametrize(
    ("question", "searched"),
    [
        ("Where did Pavle study?", "Where did he study?"),
        ("What is Pavle's degree?", "What is his degree?"),
        ("Who is pavle josic?", "Who is he?"),
        ("Pavle Josi\u0107\u2019s projects", "his projects"),
        ("How does ask-pavle cite sources?", "How does ask-pavle cite sources?"),
        ("Is pavlejosic.dev live?", "Is pavlejosic.dev live?"),
    ],
)
def test_his_name_is_searched_as_a_pronoun(question: str, searched: str) -> None:
    assert without_name(question) == searched


@pytest.mark.db
def test_his_name_does_not_favour_passages_that_spell_it_out(db: psycopg.Connection) -> None:
    person = make_chunk("cv:profile", "Profile", "Pavle, engineer.", "/cv")
    version = index(db, [*FILLER, person])
    llm = FakeLLM()
    search(db, llm, version, "Where did Pavle study?")
    assert llm.embedded == ["Where did he study?"]
    assert by_words(db, version, without_name("Where did Pavle study?")) == []


@pytest.mark.db
def test_nearest_text_found_by_meaning(db: psycopg.Connection) -> None:
    # Only stop words, so full-text search has nothing to look for.
    target = make_chunk("project:x#Why", "X: Why", "what is it and why", "/projects/x")
    version = index(db, [*FILLER, target])
    assert target in [p.chunk for p in search(db, FakeLLM(), version, "what is it and why")]


@pytest.mark.db
def test_other_versions_do_not_crowd_out_the_searched_one(db: psycopg.Connection) -> None:
    # Every version holds nearly the same vectors, so an index over all of them would spend its
    # nearest neighbours on versions that are then filtered out. The settings make Postgres choose
    # that index when it can, and make it stop at those neighbours, as pgvector 0.8 does by default.
    versions = [index(db, FILLER) for _ in range(20)]
    db.execute("analyze chunks")
    db.execute("set enable_sort = off")
    db.execute("set hnsw.iterative_scan = off")
    [question] = FakeLLM().embed(["what is it"])
    # The newest version is the active one, and the first to lose its passages.
    assert len(by_meaning(db, versions[-1], question)) == CANDIDATES


@pytest.mark.db
def test_passages_are_labelled_in_order_and_come_from_one_version(db: psycopg.Connection) -> None:
    version = index(db, [*FILLER, ACTION])
    index(db, [OPTIMIZERS])
    passages = search(db, FakeLLM(), version, "optimizers in helper-action")
    assert [p.label for p in passages] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert all(p.id == p.chunk.id for p in passages)
    assert OPTIMIZERS not in [p.chunk for p in passages]


@pytest.mark.db
def test_the_question_must_be_embedded_by_the_index_model(db: psycopg.Connection) -> None:
    version = index(db, FILLER)
    other = FakeLLM()
    other.embed_model = "other-embed"
    with pytest.raises(ModelMismatch, match="test-embed"):
        search(db, other, version, "gardening")
    assert other.embedded == []
