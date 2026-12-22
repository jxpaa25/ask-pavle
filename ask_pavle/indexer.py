"""Builds the index: reads the materials, embeds what changed and writes a new version.

    uv run python -m ask_pavle.indexer                             build a version, print its ID
    uv run python -m ask_pavle.indexer --activate                  build it and start answering from it
    uv run python -m ask_pavle.indexer --activate --version-id 7   start answering from version 7

Answers read the active version, so a build that fails halfway changes nothing for visitors. CI
builds a version, runs the evals against it and activates it only if they pass.

Needs DATABASE_URL and, to build, AI_GATEWAY_API_KEY.
"""

import argparse
import hashlib
import os
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import openai
import psycopg
import yaml

from . import store
from .banned import banned_words_in
from .chunking import Chunk, load_chunks, project_url, readme_key, readme_url
from .config import CONTENT_DIR, chat_model, embed_model
from .content import load_content
from .llm import LLM, GatewayLLM

HTTP_TIMEOUT_SECONDS = 20.0


class IndexIncomplete(store.IncompleteVersion):
    """Part of the materials has no chunk, or a chunk has no usable embedding."""


class BannedWord(Exception):
    """A chunk contains a word that must not reach the corpus."""


# --------------------------------------------------------------------------------------- sources


@dataclass(frozen=True)
class Source:
    """One public README, pinned to a commit."""

    repo: str
    """`owner/name`"""
    sha: str
    path: str


_SOURCE_FIELDS = {
    "repo": re.compile(r"[\w-]+/[\w.-]+"),
    "sha": re.compile(r"[0-9a-f]{40}"),
    "path": re.compile(r"(?:[\w-]+/)*[\w-]+\.md"),
}


def load_sources(content_dir: Path) -> list[Source]:
    """Reads content/sources.yaml. A branch name or a short sha is refused: it could move later."""
    entries = yaml.safe_load((content_dir / "sources.yaml").read_text(encoding="utf-8")) or []
    for entry in entries:
        if entry.keys() != _SOURCE_FIELDS.keys():
            raise ValueError(f"sources.yaml: an entry needs exactly repo, sha and path: {entry}")
        for name, pattern in _SOURCE_FIELDS.items():
            if not pattern.fullmatch(str(entry[name])):
                raise ValueError(f"sources.yaml: invalid {name}: {entry[name]!r}")
    return [Source(**entry) for entry in entries]


def fetch_readmes(sources: Iterable[Source], http: httpx.Client) -> dict[str, str]:
    """Downloads each README at its commit: `readme_key(...)` -> markdown."""
    readmes = {}
    for s in sources:
        response = http.get(f"https://raw.githubusercontent.com/{s.repo}/{s.sha}/{s.path}")
        response.raise_for_status()
        readmes[readme_key(s.repo, s.sha, s.path)] = response.content.decode("utf-8-sig")
    return readmes


# ---------------------------------------------------------------------------------------- checks


def _required_urls(content_dir: Path, sources: Iterable[Source]) -> set[str]:
    """What a complete index can cite: the CV, every project and every README."""
    projects = load_content(content_dir).projects
    return {
        "/cv",
        *(project_url(p.meta["slug"]) for p in projects),
        *(readme_url(s.repo, s.sha, s.path) for s in sources),
    }


def _check_coverage(urls: set[str], required: set[str]) -> None:
    missing = sorted(required - urls)
    if missing:
        raise IndexIncomplete(f"no chunks for {', '.join(missing)}")


def _check_words(chunks: Iterable[Chunk]) -> None:
    # The message names the chunks and not the words, because it ends up in build logs.
    hits = [c.source for c in chunks if banned_words_in(f"{c.title}\n{c.text}")]
    if hits:
        raise BannedWord(f"banned words in {', '.join(hits)}")


def _activate(conn: psycopg.Connection, version_id: int, required: set[str]) -> None:
    with conn.transaction():
        store.activate(conn, version_id)
        _check_coverage(store.version_urls(conn, version_id), required)


# ----------------------------------------------------------------------------------------- build


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _embed(conn: psycopg.Connection, llm: LLM, chunks: Sequence[Chunk]) -> list[list[float]]:
    """One vector per chunk. Only texts this model has not embedded before are sent to it."""
    # The title goes in too, because a section alone often does not name its project.
    texts = {_sha256(text): text for text in (_embedding_text(c) for c in chunks)}
    vectors = store.cached_embeddings(conn, llm.embed_model, list(texts))
    new = [key for key in texts if key not in vectors]
    if new:
        embedded = llm.embed([texts[key] for key in new])
        if len(embedded) != len(new):
            raise IndexIncomplete(f"asked for {len(new)} embeddings and got {len(embedded)}")
        if any(len(vector) != store.DIMS for vector in embedded):
            raise IndexIncomplete(f"{llm.embed_model} returned a vector without {store.DIMS} dimensions")
        fresh = dict(zip(new, embedded, strict=True))
        store.cache_embeddings(conn, llm.embed_model, fresh)
        vectors |= fresh
    return [vectors[_sha256(_embedding_text(c))] for c in chunks]


def _embedding_text(chunk: Chunk) -> str:
    return f"{chunk.title}\n\n{chunk.text}"


def _content_sha(chunks: Iterable[Chunk]) -> str:
    return _sha256("\n".join(f"{c.id} {c.title} {c.url}" for c in chunks))


def build_index(
    conn: psycopg.Connection,
    llm: LLM,
    content_dir: Path,
    *,
    activate: bool,
    http: httpx.Client | None = None,
) -> int:
    """Writes a new version of the index and returns its ID.

    Everything that can be checked without the model is checked before it is paid for.
    """
    sources = load_sources(content_dir)
    required = _required_urls(content_dir, sources)
    with http or httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
        chunks = load_chunks(content_dir, fetch_readmes(sources, client))
    _check_coverage({c.url for c in chunks}, required)
    _check_words(chunks)
    embeddings = _embed(conn, llm, chunks)
    with conn.transaction():
        version_id = store.create_version(
            conn, content_sha=_content_sha(chunks), embed_model=llm.embed_model, chunk_count=len(chunks)
        )
        store.insert_chunks(conn, version_id, chunks, embeddings)
        if activate:
            _activate(conn, version_id, required)
    return version_id


def activate_version(conn: psycopg.Connection, content_dir: Path, version_id: int) -> None:
    """Makes an already built version active, after the same completeness checks as a new one."""
    _activate(conn, version_id, _required_urls(content_dir, load_sources(content_dir)))


# ------------------------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ask_pavle.indexer", description="Builds the ask-pavle index.")
    parser.add_argument("--activate", action="store_true", help="answer from this version")
    parser.add_argument("--version-id", type=int, metavar="N", help="use version N instead of building one")
    args = parser.parse_args(argv)
    if args.version_id is not None and not args.activate:
        parser.error("--version-id needs --activate")

    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        store.migrate(conn)
        store.connect_ready(conn)
        try:
            if args.version_id is not None:
                version_id = args.version_id
                activate_version(conn, CONTENT_DIR, version_id)
            else:
                llm = GatewayLLM(
                    os.environ["AI_GATEWAY_API_KEY"], chat_model=chat_model(), embed_model=embed_model()
                )
                version_id = build_index(conn, llm, CONTENT_DIR, activate=args.activate)
        except (store.IncompleteVersion, BannedWord, httpx.HTTPError, openai.OpenAIError) as error:
            print(f"The index did not change: {error}", file=sys.stderr)
            return 1
    print(version_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
