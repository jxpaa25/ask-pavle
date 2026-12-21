"""The `db` fixture: a fresh schema in TEST_DATABASE_URL (Postgres with pgvector), migrated.

Without TEST_DATABASE_URL every test that uses it is skipped. Locally:
    docker run -d --rm -p 54329:5432 -e POSTGRES_PASSWORD=pg pgvector/pgvector:pg17
    TEST_DATABASE_URL=postgresql://postgres:pg@localhost:54329/postgres uv run pytest
"""

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest

from ask_pavle.store import connect_ready, migrate


@pytest.fixture
def db() -> Iterator[psycopg.Connection]:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute("create extension if not exists vector schema public")
        admin.execute(f'create schema "{schema}"')
    conn = psycopg.connect(url, autocommit=True, options=f"-c search_path={schema},public")
    try:
        migrate(conn)
        connect_ready(conn)
        yield conn
    finally:
        conn.close()
        with psycopg.connect(url, autocommit=True) as admin:
            admin.execute(f'drop schema "{schema}" cascade')
