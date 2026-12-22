"""The public API, under /api/agent on the site's own domain.

Order matters in `ask_question`: everything that can refuse a question comes before the first model
call, so a refused question costs nothing.
"""

import hmac
import logging
import time
from collections.abc import Iterator
from dataclasses import asdict
from datetime import UTC, date, datetime
from functools import lru_cache
from typing import Annotated, Any

import openai
import psycopg
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings, load_settings
from .guard import check_origin, clean_question, visitor_key
from .llm import LLM, GatewayLLM
from .pipeline import MAX_QUESTION, AskResult, IndexNotReady, Turn, ask
from .retrieval import ModelMismatch
from .store import (
    QaEntry,
    active_version,
    bump_rate,
    connect,
    drop_old_versions,
    get_eval_run,
    get_rate,
    list_eval_runs,
    log_qa,
    purge,
)

VISITOR_CAP = 8
"""Questions per visitor per day. The cap for everyone together is AGENT_DAILY_CAP."""
EVERYONE = "everyone"
"""The counter key for all visitors together. Visitor keys are 64 hex characters, so none is equal."""
MAX_TURNS = 4

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agent")

# --------------------------------------------------------------------------------- dependencies


@lru_cache
def get_settings() -> Settings:
    return load_settings()


SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_conn(settings: SettingsDep) -> Iterator[psycopg.Connection]:
    with connect(settings.database_url) as conn:
        yield conn


@lru_cache
def _gateway(settings: Settings) -> GatewayLLM:
    return GatewayLLM(
        settings.gateway_api_key, chat_model=settings.chat_model, embed_model=settings.embed_model
    )


def get_llm(settings: SettingsDep) -> LLM:
    return _gateway(settings)


def get_today() -> date:
    return datetime.now(UTC).date()


def get_visitor(request: Request, settings: SettingsDep, today: Annotated[date, Depends(get_today)]) -> str:
    # Vercel sets x-forwarded-for itself and drops what the client sent, so it cannot be faked.
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    ip = forwarded or (request.client.host if request.client else "")
    return visitor_key(ip, request.headers.get("user-agent", ""), today, settings.salt_secret)


ConnDep = Annotated[psycopg.Connection, Depends(get_conn)]
LlmDep = Annotated[LLM, Depends(get_llm)]
TodayDep = Annotated[date, Depends(get_today)]
VisitorDep = Annotated[str, Depends(get_visitor)]


def same_origin(request: Request) -> None:
    host = request.headers.get("x-forwarded-host") or request.headers.get("host")
    if not check_origin(request.headers.get("origin"), host):
        raise HTTPException(403, "wrong origin")


# -------------------------------------------------------------------------------------- requests

Question = Annotated[str, Field(max_length=MAX_QUESTION), AfterValidator(clean_question)]


class EarlierTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    q: Question
    a: Annotated[str, Field(max_length=5000)]
    """The agent's own answer, which can be longer than a question. Only its start is used."""


class AskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Question
    history: Annotated[list[EarlierTurn], Field(max_length=MAX_TURNS)] = []

    def turns(self) -> list[Turn]:
        return [Turn(q=t.q, a=t.a[:MAX_QUESTION]) for t in self.history]


# --------------------------------------------------------------------------------------- answers


def _citations(result: AskResult) -> list[dict[str, Any]]:
    unique = {line.n: {"n": line.n, "title": line.title, "url": line.url} for line in result.lines}
    return [unique[n] for n in sorted(unique)]


def _remaining(visitor: int, everyone: int, cap: int) -> int:
    return max(0, min(VISITOR_CAP - visitor, cap - everyone))


def _log(conn: psycopg.Connection, question: str, result: AskResult, seconds: float) -> None:
    entry = QaEntry(
        question=question,
        answer={
            "lines": [{"text": line.text, "n": line.n} for line in result.lines],
            "refused": result.refused,
            "fallback": result.fallback,
        },
        citations=_citations(result),
        latency_ms=round(seconds * 1000),
        tokens_in=result.usage.tokens_in,
        tokens_out=result.usage.tokens_out,
    )
    try:
        log_qa(conn, entry)
    except psycopg.Error:
        log.exception("an answer was not logged")


@router.post("/ask", dependencies=[Depends(same_origin)])
def ask_question(
    body: AskBody, conn: ConnDep, llm: LlmDep, settings: SettingsDep, today: TodayDep, visitor: VisitorDep
) -> JSONResponse:
    started = time.monotonic()
    version_id = active_version(conn)
    if version_id is None:
        raise IndexNotReady
    # The visitor's own limit comes first, so that one blocked visitor cannot use up everyone's.
    limit = JSONResponse({"error": "daily limit", "remaining": 0}, 429)
    mine = bump_rate(conn, visitor, today)
    if mine > VISITOR_CAP:
        return limit
    everyone = bump_rate(conn, EVERYONE, today)
    if everyone > settings.daily_cap:
        return limit
    result = ask(conn, llm, body.question, body.turns(), version_id)
    _log(conn, body.question, result, time.monotonic() - started)
    return JSONResponse(
        {
            "lines": [{"text": line.text, "n": line.n} for line in result.lines],
            "citations": _citations(result),
            "message": result.message,
            "refused": result.refused,
            "remaining": _remaining(mine, everyone, settings.daily_cap),
        }
    )


@router.get("/limits")
def limits(conn: ConnDep, settings: SettingsDep, today: TodayDep, visitor: VisitorDep) -> dict[str, int]:
    """How many questions this visitor has left today."""
    mine, everyone = get_rate(conn, visitor, today), get_rate(conn, EVERYONE, today)
    return {"remaining": _remaining(mine, everyone, settings.daily_cap)}


@router.get("/evals")
def evals(conn: ConnDep) -> list[dict[str, Any]]:
    """The last 20 eval runs, without their cases."""
    runs = [asdict(run) for run in list_eval_runs(conn, 20)]
    return [{key: value for key, value in run.items() if key != "cases"} for run in runs]


@router.get("/evals/{run_id}")
def eval_run(run_id: int, conn: ConnDep) -> dict[str, Any]:
    run = get_eval_run(conn, run_id)
    if run is None:
        raise HTTPException(404, "no such eval run")
    return asdict(run)


@router.post("/cron/purge")
def purge_old_logs(request: Request, conn: ConnDep, settings: SettingsDep) -> dict[str, int]:
    """Deletes questions older than 14 days, counters older than 2 and index versions older than 7 that
    are not in use. Vercel calls it every night (`schedules` in the site's vercel.json) with
    CRON_SECRET, and nobody else may."""
    sent = request.headers.get("authorization", "")
    expected = f"Bearer {settings.cron_secret}"
    if not settings.cron_secret or not hmac.compare_digest(sent.encode(), expected.encode()):
        raise HTTPException(401, "unauthorized")
    now = datetime.now(UTC)
    questions, counters = purge(conn, now)
    return {"qa_log": questions, "rate_counters": counters, "index_versions": drop_old_versions(conn, now)}


@router.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


# ---------------------------------------------------------------------------------------- errors


def _invalid(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse({"error": "invalid question"}, 422)


def _http_error(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, StarletteHTTPException)
    return JSONResponse({"error": error.detail}, error.status_code, headers=error.headers)


def _not_ready(_: Request, error: Exception) -> JSONResponse:
    log.error("the index is not ready: %s", error or "no active version")
    return JSONResponse({"error": "index not ready"}, 503)


def _unavailable(_: Request, error: Exception) -> JSONResponse:
    log.error("the model or the database failed", exc_info=error)
    return JSONResponse({"error": "unavailable"}, 503)


def create_app() -> FastAPI:
    app = FastAPI(title="ask-pavle", docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(router)
    app.add_exception_handler(RequestValidationError, _invalid)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    for not_ready in (IndexNotReady, ModelMismatch):
        app.add_exception_handler(not_ready, _not_ready)
    for unavailable in (openai.OpenAIError, psycopg.Error):
        app.add_exception_handler(unavailable, _unavailable)
    return app
