from datetime import UTC, date, datetime, timedelta

import psycopg
import pytest
from pgvector import Vector

from ask_pavle.chunking import make_chunk
from ask_pavle.store import (
    DIMS,
    EvalRun,
    IncompleteVersion,
    QaEntry,
    activate,
    active_version,
    bump_rate,
    create_version,
    drop_old_versions,
    insert_chunks,
    list_eval_runs,
    log_qa,
    migrate,
    purge,
    save_eval_run,
)

pytestmark = pytest.mark.db


def vec(i: int) -> list[float]:
    v = [0.0] * DIMS
    v[i] = 1.0
    return v


CHUNKS = [
    make_chunk(
        "project:nncraft#Summary", "NNCraft: Summary", "Backpropagation written by hand in NumPy.", "/x"
    ),
    make_chunk("cv:profile", "Profile", "Based in Belgrade, Serbia.", "/cv"),
]


def full_version(conn: psycopg.Connection, sha: str) -> int:
    v = create_version(conn, content_sha=sha, embed_model="test-embed", chunk_count=len(CHUNKS))
    insert_chunks(conn, v, CHUNKS, [vec(0), vec(1)])
    return v


def test_migrate_is_idempotent(db: psycopg.Connection) -> None:
    migrate(db)
    migrate(db)


def test_no_active_version_at_first(db: psycopg.Connection) -> None:
    assert active_version(db) is None


def test_only_one_active_version(db: psycopg.Connection) -> None:
    first = full_version(db, "a")
    second = full_version(db, "b")
    activate(db, first)
    assert active_version(db) == first
    activate(db, second)
    assert active_version(db) == second
    row = db.execute("select count(*) from index_versions where active").fetchone()
    assert row == (1,)
    with pytest.raises(psycopg.errors.UniqueViolation):
        db.execute("update index_versions set active = true")


def test_activation_refuses_an_incomplete_version(db: psycopg.Connection) -> None:
    v = create_version(db, content_sha="c", embed_model="test-embed", chunk_count=3)
    insert_chunks(db, v, CHUNKS, [vec(0), vec(1)])
    with pytest.raises(IncompleteVersion):
        activate(db, v)
    empty = create_version(db, content_sha="d", embed_model="test-embed", chunk_count=0)
    with pytest.raises(IncompleteVersion):
        activate(db, empty)
    assert active_version(db) is None


def test_old_versions_go_but_never_the_active_one(db: psycopg.Connection) -> None:
    old_active, old, new = (full_version(db, sha) for sha in "abc")
    activate(db, old_active)
    db.execute("update index_versions set created_at = now() - interval '8 days' where id <> %s", (new,))
    assert drop_old_versions(db, datetime.now(UTC)) == 1
    left = {row[0] for row in db.execute("select distinct version_id from chunks").fetchall()}
    assert left == {old_active, new} and old not in left


def test_chunks_get_full_text_search_and_vectors(db: psycopg.Connection) -> None:
    v = full_version(db, "e")
    hit = db.execute(
        "select id from chunks where version_id = %s"
        " and tsv @@ plainto_tsquery('english', 'backpropagation')",
        (v,),
    ).fetchall()
    assert hit == [(CHUNKS[0].id,)]
    nearest = db.execute(
        "select id from chunks where version_id = %s order by embedding <=> %s limit 1",
        (v, Vector(vec(1))),
    ).fetchone()
    assert nearest == (CHUNKS[1].id,)


def test_insert_needs_one_embedding_per_chunk(db: psycopg.Connection) -> None:
    v = create_version(db, content_sha="f", embed_model="test-embed", chunk_count=2)
    with pytest.raises(ValueError):
        insert_chunks(db, v, CHUNKS, [vec(0)])


def test_bump_rate_counts_per_day(db: psycopg.Connection) -> None:
    today = date(2026, 12, 21)
    assert bump_rate(db, "visitor", today) == 1
    assert bump_rate(db, "visitor", today) == 2
    assert bump_rate(db, "other", today) == 1
    assert bump_rate(db, "visitor", today + timedelta(days=1)) == 1


def test_purge_respects_14_and_2_days(db: psycopg.Connection) -> None:
    now = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
    for age in (timedelta(days=13, hours=23), timedelta(days=14, hours=1)):
        log_qa(
            db,
            QaEntry(
                question="q", answer={"lines": []}, citations=[], latency_ms=1, tokens_in=1, tokens_out=1
            ),
        )
        db.execute("update qa_log set created_at = %s where id = (select max(id) from qa_log)", (now - age,))
    for days in (2, 3):
        bump_rate(db, "visitor", now.date() - timedelta(days=days))
    assert purge(db, now) == (1, 1)
    assert db.execute("select count(*) from qa_log").fetchone() == (1,)
    left = db.execute("select day from rate_counters").fetchall()
    assert left == [(now.date() - timedelta(days=2),)]


def test_eval_runs_newest_first(db: psycopg.Connection) -> None:
    for sha, passed in (("aaa", False), ("bbb", True)):
        save_eval_run(
            db,
            EvalRun(
                git_sha=sha,
                deployment_url=f"https://{sha}.example",
                model="m",
                passed=passed,
                summary={"cases": 1},
                cases=[{"id": "c1", "passed": passed}],
            ),
        )
    runs = list_eval_runs(db, limit=5)
    assert [r.git_sha for r in runs] == ["bbb", "aaa"]
    assert runs[0].passed is True and runs[0].cases == [{"id": "c1", "passed": True}]
    assert runs[0].id is not None and runs[0].created_at is not None
