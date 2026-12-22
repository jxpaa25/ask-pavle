"""Postgres access for the agent: migrations, the versioned index, logs, rate counters, eval runs.

Every function takes an open connection in autocommit mode; the ones that write more than one
statement wrap them in a transaction themselves.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, LiteralString

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from .chunking import Chunk

DIMS = 1536
"""Embedding size (text-embedding-3-small). The `vector(1536)` columns in the migrations match it."""

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"
QA_LOG_DAYS = 14
RATE_COUNTER_DAYS = 2
OLD_VERSION_DAYS = 7


class IncompleteVersion(Exception):
    """An index version without all of its chunks cannot become active."""


@dataclass(frozen=True)
class QaEntry:
    question: str
    answer: Any
    citations: Any
    latency_ms: int
    tokens_in: int
    tokens_out: int


@dataclass(frozen=True)
class EvalRun:
    git_sha: str
    deployment_url: str
    model: str
    passed: bool
    summary: dict[str, Any]
    cases: list[Any] = field(default_factory=list)
    id: int | None = None
    created_at: datetime | None = None


def migrate(conn: psycopg.Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Applies the migrations not applied yet, in name order, each in its own transaction."""
    conn.execute(
        "create table if not exists schema_migrations"
        " (name text primary key, applied_at timestamptz default now())"
    )
    done = {row[0] for row in conn.execute("select name from schema_migrations").fetchall()}
    applied = []
    for path in sorted(migrations_dir.glob("*.sql")):
        if path.name in done:
            continue
        with conn.transaction():
            conn.execute(path.read_text(encoding="utf-8").encode())
            conn.execute("insert into schema_migrations (name) values (%s)", (path.name,))
        applied.append(path.name)
    return applied


def connect_ready(conn: psycopg.Connection) -> psycopg.Connection:
    """Registers the vector type on `conn` (after the extension exists)."""
    register_vector(conn)
    return conn


def connect(url: str) -> psycopg.Connection:
    """A connection for one request or job. Close it with `with`.

    Prepared statements stay off: DATABASE_URL goes through Neon's pooler, where the next statement
    can land on a server connection that never saw them.
    """
    return connect_ready(psycopg.connect(url, autocommit=True, prepare_threshold=None))


# --------------------------------------------------------------------------------------- index


def active_version(conn: psycopg.Connection) -> int | None:
    row = conn.execute("select id from index_versions where active").fetchone()
    return None if row is None else int(row[0])


def create_version(conn: psycopg.Connection, *, content_sha: str, embed_model: str, chunk_count: int) -> int:
    row = conn.execute(
        "insert into index_versions (content_sha, embed_model, dims, chunk_count)"
        " values (%s, %s, %s, %s) returning id",
        (content_sha, embed_model, DIMS, chunk_count),
    ).fetchone()
    assert row is not None
    return int(row[0])


def insert_chunks(
    conn: psycopg.Connection, version_id: int, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "insert into chunks (version_id, id, source, title, text, url, embedding)"
            " values (%s, %s, %s, %s, %s, %s, %s)",
            [
                (version_id, c.id, c.source, c.title, c.text, c.url, Vector(list(e)))
                for c, e in zip(chunks, embeddings, strict=True)
            ],
        )


def version_urls(conn: psycopg.Connection, version_id: int) -> set[str]:
    """Every URL that answers from this version can cite."""
    rows = conn.execute("select distinct url from chunks where version_id = %s", (version_id,)).fetchall()
    return {row[0] for row in rows}


def project_lines(conn: psycopg.Connection, version_id: int) -> list[str]:
    """`<title>: <tagline>.` of each project: the first line of its overview (`project:<slug>`)."""
    rows = conn.execute(
        "select split_part(text, E'\\n', 1) from chunks"
        " where version_id = %s and source ~ '^project:[^#]+$' order by source",
        (version_id,),
    ).fetchall()
    return [str(row[0]) for row in rows]


def drop_old_versions(conn: psycopg.Connection, now: datetime) -> int:
    """Deletes versions older than 7 days that are not active. Every change builds a new one; an old
    one can be built again from the same commit, mostly from the cache."""
    cutoff = now - timedelta(days=OLD_VERSION_DAYS)
    return conn.execute("delete from index_versions where not active and created_at < %s", (cutoff,)).rowcount


def cached_embeddings(conn: psycopg.Connection, model: str, hashes: Sequence[str]) -> dict[str, list[float]]:
    """The embeddings `model` already made, by the hash of the embedded text."""
    rows = conn.execute(
        "select chunk_hash, embedding from embed_cache where model = %s and chunk_hash = any(%s)",
        (model, list(hashes)),
    ).fetchall()
    return {row[0]: row[1].to_list() for row in rows}


def cache_embeddings(conn: psycopg.Connection, model: str, embeddings: Mapping[str, Sequence[float]]) -> None:
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "insert into embed_cache (chunk_hash, model, embedding) values (%s, %s, %s)"
            " on conflict (chunk_hash, model) do nothing",
            [(key, model, Vector(list(e))) for key, e in embeddings.items()],
        )


def activate(conn: psycopg.Connection, version_id: int) -> None:
    """Makes `version_id` the one active version, if it holds every chunk it was created for."""
    with conn.transaction():
        row = conn.execute(
            "select v.chunk_count, (select count(*) from chunks c where c.version_id = v.id)"
            " from index_versions v where v.id = %s for update",
            (version_id,),
        ).fetchone()
        if row is None:
            raise IncompleteVersion(f"version {version_id} does not exist")
        expected, present = int(row[0]), int(row[1])
        if expected == 0 or present != expected:
            raise IncompleteVersion(f"version {version_id} has {present} of {expected} chunks")
        conn.execute("update index_versions set active = false where active")
        conn.execute("update index_versions set active = true where id = %s", (version_id,))


# ------------------------------------------------------------------------------- logs and limits


def log_qa(conn: psycopg.Connection, entry: QaEntry) -> None:
    conn.execute(
        "insert into qa_log (question, answer, citations, latency_ms, tokens_in, tokens_out)"
        " values (%s, %s, %s, %s, %s, %s)",
        (
            entry.question,
            Jsonb(entry.answer),
            Jsonb(entry.citations),
            entry.latency_ms,
            entry.tokens_in,
            entry.tokens_out,
        ),
    )


def bump_rate(conn: psycopg.Connection, key: str, day: date) -> int:
    """Counts one more question for `key` on `day`; returns the new count."""
    row = conn.execute(
        "insert into rate_counters (key, day, count) values (%s, %s, 1)"
        " on conflict (key, day) do update set count = rate_counters.count + 1 returning count",
        (key, day),
    ).fetchone()
    assert row is not None
    return int(row[0])


def get_rate(conn: psycopg.Connection, key: str, day: date) -> int:
    row = conn.execute("select count from rate_counters where key = %s and day = %s", (key, day)).fetchone()
    return 0 if row is None else int(row[0])


def purge(conn: psycopg.Connection, now: datetime) -> tuple[int, int]:
    """Deletes questions older than 14 days and rate counters older than 2 days: (questions, counters)."""
    with conn.transaction():
        qa = conn.execute("delete from qa_log where created_at < %s", (now - timedelta(days=QA_LOG_DAYS),))
        rc = conn.execute(
            "delete from rate_counters where day < %s", (now.date() - timedelta(days=RATE_COUNTER_DAYS),)
        )
    return qa.rowcount, rc.rowcount


# ------------------------------------------------------------------------------------------ evals


def save_eval_run(conn: psycopg.Connection, run: EvalRun) -> int:
    row = conn.execute(
        "insert into eval_runs (git_sha, deployment_url, model, passed, summary, cases)"
        " values (%s, %s, %s, %s, %s, %s) returning id",
        (run.git_sha, run.deployment_url, run.model, run.passed, Jsonb(run.summary), Jsonb(run.cases)),
    ).fetchone()
    assert row is not None
    return int(row[0])


_EVAL_COLUMNS: LiteralString = "id, created_at, git_sha, deployment_url, model, passed, summary, cases"


def _eval_run(row: tuple[Any, ...]) -> EvalRun:
    return EvalRun(
        id=row[0],
        created_at=row[1],
        git_sha=row[2],
        deployment_url=row[3],
        model=row[4],
        passed=row[5],
        summary=row[6],
        cases=row[7],
    )


def list_eval_runs(conn: psycopg.Connection, limit: int = 20) -> list[EvalRun]:
    rows = conn.execute(
        f"select {_EVAL_COLUMNS} from eval_runs order by created_at desc, id desc limit %s", (limit,)
    ).fetchall()
    return [_eval_run(row) for row in rows]


def get_eval_run(conn: psycopg.Connection, run_id: int) -> EvalRun | None:
    row = conn.execute(f"select {_EVAL_COLUMNS} from eval_runs where id = %s", (run_id,)).fetchone()
    return None if row is None else _eval_run(row)
