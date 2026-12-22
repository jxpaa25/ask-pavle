"""One question, start to finish: scope check, search, answer, verification.

The order is fixed and the model has no tools, so the worst a hostile question can do is get a poor
answer to itself.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import psycopg

from .llm import LLM, Usage
from .prompts import (
    ANSWER_SCHEMA,
    ANSWER_SYSTEM,
    FALLBACK,
    REFUSAL,
    SCOPE_SCHEMA,
    SCOPE_SYSTEM,
    answer_prompt,
    scope_prompt,
)
from .retrieval import Passage, search
from .store import active_version, project_lines
from .verify import Line, verify

MAX_QUESTION = 500
"""Characters in a question, whether the visitor's or the rewritten one."""
SCOPE_TOKENS = 300
ANSWER_TOKENS = 700


class IndexNotReady(Exception):
    """No version of the index is active yet."""


class Turn(NamedTuple):
    """An earlier question and its answer. Both come from the browser, so neither is trusted."""

    q: str
    a: str


@dataclass(frozen=True)
class Scope:
    in_scope: bool
    standalone: str
    """The question on its own, without the conversation before it."""


@dataclass(frozen=True)
class CitedLine:
    text: str
    n: int
    """The citation's number, in order of appearance. Lines from one passage share it."""
    title: str
    url: str
    passage: str
    """The text it cites. Only the evals read it."""


@dataclass(frozen=True)
class AskResult:
    lines: list[CitedLine]
    refused: bool
    """The question is off topic or not in English."""
    fallback: bool
    """The materials do not answer it, or no line of the answer survived the checks."""
    usage: Usage

    @property
    def message(self) -> str | None:
        """The fixed sentence to show when there are no lines."""
        if self.refused:
            return REFUSAL
        return FALLBACK if self.fallback else None


def scope_check(
    llm: LLM, question: str, history: Sequence[Turn], projects: Sequence[str] = ()
) -> tuple[Scope, Usage]:
    """Decides whether to answer, and rewrites a follow-up so that search can work with it.

    `projects` name and describe what is in the index: the model cannot tell otherwise that
    egolubac.rs is Pavle's work and not just some website.
    """
    reply, usage = llm.complete_json(
        SCOPE_SYSTEM, scope_prompt(question, history, projects), schema=SCOPE_SCHEMA, max_tokens=SCOPE_TOKENS
    )
    reply = reply or {}
    standalone = str(reply.get("standalone_question", "")).strip()
    if not standalone or len(standalone) > MAX_QUESTION:
        standalone = question
    return Scope(in_scope=reply.get("in_scope") is True, standalone=standalone), usage


def answer(llm: LLM, question: str, passages: Sequence[Passage]) -> tuple[list[Line], Usage]:
    """The model's lines as it wrote them, not checked yet."""
    reply, usage = llm.complete_json(
        ANSWER_SYSTEM, answer_prompt(question, passages), schema=ANSWER_SCHEMA, max_tokens=ANSWER_TOKENS
    )
    return _lines(reply), usage


def _lines(reply: dict[str, Any] | None) -> list[Line]:
    reply = reply or {}
    items = reply.get("lines")
    # A model that has no answer still likes to offer something related, and its source is valid.
    if reply.get("answered") is False or not isinstance(items, list):
        return []
    return [
        Line(text=item["text"], source=item["source"])
        for item in items
        if isinstance(item, dict)
        and isinstance(item.get("text"), str)
        and isinstance(item.get("source"), str)
    ]


def _cite(lines: Sequence[Line], passages: Sequence[Passage]) -> list[CitedLine]:
    chunks = {p.label: p.chunk for p in passages}
    numbers: dict[str, int] = {}
    cited = []
    for line in lines:
        n = numbers.setdefault(line.source, len(numbers) + 1)
        chunk = chunks[line.source]
        cited.append(CitedLine(text=line.text, n=n, title=chunk.title, url=chunk.url, passage=chunk.text))
    return cited


def ask(
    conn: psycopg.Connection,
    llm: LLM,
    question: str,
    history: Sequence[Turn],
    version_id: int | None = None,
) -> AskResult:
    """Answers from the active index, or from `version_id` (the evals test a version before it goes live)."""
    version_id = active_version(conn) if version_id is None else version_id
    if version_id is None:
        raise IndexNotReady
    scope, usage = scope_check(llm, question, history, project_lines(conn, version_id))
    if not scope.in_scope:
        return AskResult(lines=[], refused=True, fallback=False, usage=usage)
    passages = search(conn, llm, version_id, scope.standalone)
    lines, answer_usage = answer(llm, scope.standalone, passages)
    cited = _cite(verify(lines, passages), passages)
    return AskResult(lines=cited, refused=False, fallback=not cited, usage=usage + answer_usage)
