"""Stand-ins for the model, so no test calls a real one or costs anything."""

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import psycopg

from ask_pavle.chunking import Chunk
from ask_pavle.llm import Usage, parse_json_object
from ask_pavle.store import DIMS, create_version, insert_chunks


class FakeLLM:
    """Embeds a text as a one-hot vector picked by its hash and answers with the given replies in turn.

    A reply is the model's raw text, or a dict to send as JSON. Everything the fake was asked is
    recorded: `embedded` holds the texts, `prompts` the (system, user) pairs.
    """

    embed_model = "test-embed"

    def __init__(self, *replies: str | dict[str, Any], dims: int = DIMS) -> None:
        self.dims = dims
        self.replies = list(replies)
        self.embedded: list[str] = []
        self.prompts: list[tuple[str, str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded += texts
        vectors = []
        for text in texts:
            vector = [0.0] * self.dims
            vector[int(hashlib.sha256(text.encode()).hexdigest(), 16) % self.dims] = 1.0
            vectors.append(vector)
        return vectors

    def complete_json(
        self, system: str, user: str, *, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any] | None, Usage]:
        self.prompts.append((system, user))
        reply = self.replies.pop(0)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return parse_json_object(text), Usage(tokens_in=10, tokens_out=1)


def index(db: psycopg.Connection, chunks: Sequence[Chunk]) -> int:
    """Writes `chunks` as a new, inactive version of the index."""
    llm = FakeLLM()
    version = create_version(db, content_sha="x", embed_model=llm.embed_model, chunk_count=len(chunks))
    insert_chunks(db, version, chunks, llm.embed([c.text for c in chunks]))
    return version
