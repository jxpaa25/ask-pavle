import hashlib
from pathlib import Path

import httpx
import psycopg
import pytest
from fakes import FakeLLM

from ask_pavle import indexer
from ask_pavle.banned import banned_words_in
from ask_pavle.config import CONTENT_DIR
from ask_pavle.indexer import (
    BannedWord,
    IndexIncomplete,
    Source,
    activate_version,
    build_index,
    fetch_readmes,
    load_sources,
)
from ask_pavle.store import IncompleteVersion, active_version

SHA = "a" * 40
README_URL = f"https://raw.githubusercontent.com/someone/demo/{SHA}/README.md"

PROFILE = """\
name: Test Person
titles: [Engineer]
location: Somewhere
availability: [Remote]
email: test@example.com
links: { github: https://github.com/someone, linkedin: https://linkedin.com/in/someone }
summary: Builds things.
agency: { name: null, url: null }
languages: [{ name: English, level: fluent }]
"""

PROJECT = """\
---
slug: demo
title: Demo
tagline: A demo
status: finished
order: 1
tier: main
stack: [Python]
repo: { url: https://github.com/someone/demo, public: true }
summary: A demo project.
---
## Decisions

It uses one file.
"""


@pytest.fixture
def content(tmp_path: Path) -> Path:
    """A small content/ folder: a profile, one project and one README source."""
    (tmp_path / "projects").mkdir()
    (tmp_path / "projects" / "demo.md").write_text(PROJECT, encoding="utf-8")
    (tmp_path / "profile.yaml").write_text(PROFILE, encoding="utf-8")
    for name in ("skills", "experience", "education", "certificates", "currently"):
        (tmp_path / f"{name}.yaml").write_text("[]\n", encoding="utf-8")
    write_sources(tmp_path, f"[{{ repo: someone/demo, sha: {SHA}, path: README.md }}]")
    return tmp_path


def write_sources(content: Path, text: str) -> None:
    (content / "sources.yaml").write_text(text, encoding="utf-8")


def github(readme: str = "# demo\n\n## Install\n\nRun it.\n", status: int = 200) -> httpx.Client:
    """An HTTP client that answers every request with `readme`."""
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(status, text=readme)))


def count(db: psycopg.Connection, table: str) -> int:
    row = db.execute(f"select count(*) from {table}".encode()).fetchone()
    assert row is not None
    return int(row[0])


# --------------------------------------------------------------------------------------- sources


@pytest.mark.skipif(not (CONTENT_DIR / "sources.yaml").is_file(), reason="needs the site's content/ folder")
def test_the_real_sources_are_valid() -> None:
    assert load_sources(CONTENT_DIR)


@pytest.mark.parametrize(
    "entry",
    [
        "{ repo: someone/demo, sha: main, path: README.md }",
        "{ repo: someone/demo, sha: abc1234, path: README.md }",
        f"{{ repo: demo, sha: {SHA}, path: README.md }}",
        f"{{ repo: someone/demo, sha: {SHA}, path: ../README.md }}",
        f"{{ repo: someone/demo, sha: {SHA} }}",
    ],
)
def test_a_source_must_be_pinned_to_a_full_commit(content: Path, entry: str) -> None:
    write_sources(content, f"[{entry}]")
    with pytest.raises(ValueError, match=r"sources\.yaml"):
        load_sources(content)


def test_readmes_fetched_at_pinned_sha() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        # Some editors save a byte order mark, which would hide the title from the chunker.
        return httpx.Response(200, content=b"\xef\xbb\xbf# demo\n")

    source = Source(repo="someone/demo", sha=SHA, path="README.md")
    readmes = fetch_readmes([source], httpx.Client(transport=httpx.MockTransport(handler)))
    assert seen == [README_URL]
    assert readmes == {f"someone/demo@{SHA}/README.md": "# demo\n"}


def test_a_missing_readme_stops_the_build() -> None:
    source = Source(repo="someone/demo", sha=SHA, path="README.md")
    with pytest.raises(httpx.HTTPStatusError):
        fetch_readmes([source], github("not found", status=404))


# ------------------------------------------------------------------------------------- the index


@pytest.mark.db
def test_build_covers_the_cv_every_project_and_every_source(db: psycopg.Connection, content: Path) -> None:
    version = build_index(db, FakeLLM(), content, activate=True, http=github())
    assert active_version(db) == version
    sources = {r[0] for r in db.execute("select source from chunks where version_id = %s", (version,))}
    assert sources == {
        "cv:profile",
        "project:demo",
        "project:demo#Decisions",
        "readme:demo@aaaaaaa#Install",
    }


@pytest.mark.db
def test_index_uses_cache(db: psycopg.Connection, content: Path) -> None:
    first = FakeLLM()
    build_index(db, first, content, activate=False, http=github())
    assert len(first.embedded) == 4
    # The title is embedded too: a section alone often does not name its project.
    assert "Demo: Decisions\n\nIt uses one file." in first.embedded

    second = FakeLLM()
    build_index(db, second, content, activate=False, http=github())
    assert second.embedded == []

    third = FakeLLM()
    build_index(db, third, content, activate=False, http=github("# demo\n\n## Install\n\nRun it twice.\n"))
    assert third.embedded == ["demo README: Install\n\nRun it twice."]


@pytest.mark.db
def test_the_cache_is_per_model(db: psycopg.Connection, content: Path) -> None:
    build_index(db, FakeLLM(), content, activate=False, http=github())
    other = FakeLLM()
    other.embed_model = "other-embed"
    build_index(db, other, content, activate=False, http=github())
    assert len(other.embedded) == 4


@pytest.mark.db
def test_incomplete_index_is_not_activated(db: psycopg.Connection, content: Path) -> None:
    good = build_index(db, FakeLLM(), content, activate=True, http=github())
    changed = github("# demo\n\n## Install\n\nChanged.\n")
    with pytest.raises(IndexIncomplete):
        build_index(db, FakeLLM(dims=3), content, activate=True, http=changed)
    assert active_version(db) == good
    assert count(db, "index_versions") == 1
    assert count(db, "embed_cache") == 4


@pytest.mark.db
def test_a_source_without_text_stops_the_build_before_any_embedding(
    db: psycopg.Connection, content: Path
) -> None:
    llm = FakeLLM()
    with pytest.raises(IndexIncomplete, match="someone/demo"):
        build_index(db, llm, content, activate=True, http=github("# demo\n"))
    assert llm.embedded == []
    assert count(db, "index_versions") == 0


@pytest.mark.db
def test_a_banned_word_stops_the_build_before_any_embedding(
    db: psycopg.Connection, content: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    banned = frozenset({hashlib.sha256(b"forbidden").hexdigest()})
    monkeypatch.setattr(indexer, "banned_words_in", lambda text: banned_words_in(text, banned))
    llm = FakeLLM()
    with pytest.raises(BannedWord) as error:
        build_index(db, llm, content, activate=True, http=github("## Install\n\nA Forbidden word.\n"))
    assert "readme:demo@aaaaaaa#Install" in str(error.value)
    assert "forbidden" not in str(error.value).lower()
    assert llm.embedded == []


@pytest.mark.db
def test_a_built_version_is_activated_later(db: psycopg.Connection, content: Path) -> None:
    old = build_index(db, FakeLLM(), content, activate=True, http=github())
    new = build_index(db, FakeLLM(), content, activate=False, http=github())
    assert active_version(db) == old
    activate_version(db, content, new)
    assert active_version(db) == new


@pytest.mark.db
def test_late_activation_makes_the_same_checks(db: psycopg.Connection, content: Path) -> None:
    old = build_index(db, FakeLLM(), content, activate=True, http=github())
    new = build_index(db, FakeLLM(), content, activate=False, http=github())
    one = f"{{ repo: someone/demo, sha: {SHA}, path: README.md }}"
    write_sources(content, f"[{one}, {{ repo: someone/other, sha: {SHA}, path: README.md }}]")
    with pytest.raises(IndexIncomplete, match="someone/other"):
        activate_version(db, content, new)
    with pytest.raises(IncompleteVersion, match="does not exist"):
        activate_version(db, content, new + 100)
    assert active_version(db) == old


def test_a_version_id_needs_activate(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        indexer.main(["--version-id", "3"])
    assert "--activate" in capsys.readouterr().err
