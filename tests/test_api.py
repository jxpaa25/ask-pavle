from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx2
import openai
import psycopg
import pytest
from fakes import FakeLLM, index
from fastapi.testclient import TestClient

from ask_pavle import api
from ask_pavle.chunking import make_chunk
from ask_pavle.config import Settings, load_settings
from ask_pavle.llm import Usage
from ask_pavle.prompts import FALLBACK, REFUSAL
from ask_pavle.store import EvalRun, QaEntry, activate, bump_rate, log_qa, save_eval_run
from main import app

IP = "203.0.113.7"
TODAY = date(2026, 12, 22)
NET = make_chunk("project:net", "Net: overview", "Net: A library.\nIt has Adam.", "/projects/net")
IN_SCOPE = {"in_scope": True, "standalone_question": "What is Net?"}
ANSWER = {"missing": "", "answered": True, "lines": [{"text": "Net has Adam.", "source": "S1"}]}
SETTINGS = Settings(
    database_url="",
    gateway_api_key="",
    chat_model="",
    embed_model="",
    daily_cap=25,
    salt_secret="s",
    cron_secret="cron",
)
HEADERS = {"origin": "http://testserver", "x-forwarded-for": f"{IP}, 10.0.0.1", "user-agent": "Firefox"}


class Model(FakeLLM):
    """Answers every question with the same line."""

    def complete_json(
        self, system: str, user: str, *, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any] | None, Usage]:
        self.replies = self.replies or [IN_SCOPE, ANSWER]
        return super().complete_json(system, user, schema=schema, max_tokens=max_tokens)


class Site:
    """The API with a test database, a fake model and a clock that tests can move."""

    def __init__(self, db: psycopg.Connection) -> None:
        self.db = db
        self.llm = Model()
        self.today = TODAY
        self.client = TestClient(app, headers=HEADERS)

    def ask(self, question: str = "What is Net?", **headers: str) -> httpx2.Response:
        return self.client.post("/api/agent/ask", json={"question": question}, headers=headers)


@pytest.fixture
def site(db: psycopg.Connection) -> Iterator[Site]:
    site = Site(db)
    app.dependency_overrides = {
        api.get_settings: lambda: SETTINGS,
        api.get_conn: lambda: db,
        api.get_llm: lambda: site.llm,
        api.get_today: lambda: site.today,
    }
    yield site
    app.dependency_overrides = {}


@pytest.fixture
def ready(site: Site) -> Site:
    activate(site.db, index(site.db, [NET]))
    return site


# --------------------------------------------------------------------------------------- answers


@pytest.mark.db
def test_an_answer_has_lines_citations_and_the_questions_left(ready: Site) -> None:
    response = ready.ask()
    assert response.status_code == 200
    assert response.json() == {
        "lines": [{"text": "Net has Adam.", "n": 1}],
        "citations": [{"n": 1, "title": "Net: overview", "url": "/projects/net"}],
        "message": None,
        "refused": False,
        "remaining": 7,
    }


@pytest.mark.db
def test_a_refusal_and_an_unknown_have_a_message_and_no_lines(ready: Site) -> None:
    ready.llm.replies = [{"in_scope": False, "standalone_question": ""}]
    refused = ready.ask("What is the capital of France?").json()
    assert refused["message"] == REFUSAL and refused["refused"] and refused["lines"] == []
    ready.llm.replies = [IN_SCOPE, {"missing": "all", "answered": False, "lines": []}]
    unknown = ready.ask().json()
    assert unknown["message"] == FALLBACK and not unknown["refused"] and unknown["citations"] == []


@pytest.mark.db
def test_the_conversation_reaches_the_scope_check(ready: Site) -> None:
    long_answer = "A" * 3000
    body = {"question": "And?", "history": [{"q": "What is\nNet?", "a": long_answer}]}
    assert ready.client.post("/api/agent/ask", json=body).status_code == 200
    prompt = ready.llm.prompts[0][1]
    # The agent's own answers can be long, so they are cut instead of refused.
    assert "What is Net?" in prompt and "A" * 500 in prompt and "A" * 501 not in prompt


# ---------------------------------------------------------------------------------------- limits


@pytest.mark.db
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "   "},
        {"question": "\x00\x01"},
        {"question": "x" * 501},
        {"question": 5},
        {"question": "ok", "extra": 1},
        {"question": "ok", "history": [{"q": "a", "a": "b"}] * 5},
        {"question": "ok", "history": [{"q": "x" * 501, "a": "b"}]},
        {"question": "ok", "history": "none"},
    ],
)
def test_rejects_long_and_blank_questions_without_model_calls(ready: Site, body: dict[str, Any]) -> None:
    response = ready.client.post("/api/agent/ask", json=body)
    assert response.status_code == 422
    assert response.json() == {"error": "invalid question"}
    assert ready.llm.prompts == [] and ready.llm.embedded == []
    assert ready.client.get("/api/agent/limits").json() == {"remaining": 8}


@pytest.mark.db
def test_cross_origin_is_403(ready: Site) -> None:
    response = ready.ask(origin="https://evil.example")
    assert response.status_code == 403 and response.json() == {"error": "wrong origin"}
    without = {k: v for k, v in HEADERS.items() if k != "origin"}
    client = TestClient(app, headers=without)
    assert client.post("/api/agent/ask", json={"question": "What is Net?"}).status_code == 403
    assert ready.llm.prompts == []


@pytest.mark.db
def test_a_visitor_has_eight_questions_a_day(ready: Site) -> None:
    assert [ready.ask().json()["remaining"] for _ in range(8)] == [7, 6, 5, 4, 3, 2, 1, 0]
    calls = len(ready.llm.prompts)
    blocked = ready.ask()
    assert blocked.status_code == 429
    assert blocked.json() == {"error": "daily limit", "remaining": 0}
    assert len(ready.llm.prompts) == calls
    assert ready.client.get("/api/agent/limits").json() == {"remaining": 0}
    # A blocked visitor does not use up the questions of everyone else.
    assert ready.ask(**{"x-forwarded-for": "203.0.113.8"}).json()["remaining"] == 7


def test_everyone_together_gets_100_questions_a_day(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DATABASE_URL", "AI_GATEWAY_API_KEY", "AGENT_SALT_SECRET"):
        monkeypatch.setenv(name, "x")
    monkeypatch.delenv("AGENT_DAILY_CAP", raising=False)
    assert load_settings().daily_cap == 100
    monkeypatch.setenv("AGENT_DAILY_CAP", "30")
    assert load_settings().daily_cap == 30


@pytest.mark.db
def test_daily_cap_and_midnight_reset(ready: Site) -> None:
    def ask(n: int) -> httpx2.Response:
        return ready.ask(**{"x-forwarded-for": f"198.51.100.{n}"})

    assert [ask(n).status_code for n in range(25)] == [200] * 25
    blocked = ask(99)
    assert blocked.status_code == 429 and blocked.json()["remaining"] == 0
    assert ready.client.get("/api/agent/limits").json() == {"remaining": 0}
    ready.today = TODAY + timedelta(days=1)
    assert ready.client.get("/api/agent/limits").json() == {"remaining": 8}
    assert ask(99).status_code == 200


@pytest.mark.db
def test_the_count_shown_never_exceeds_what_is_left_for_everyone(ready: Site) -> None:
    for _ in range(22):
        bump_rate(ready.db, api.EVERYONE, TODAY)
    assert ready.client.get("/api/agent/limits").json() == {"remaining": 3}
    assert ready.ask().json()["remaining"] == 2


# -------------------------------------------------------------------------------------- failures


@pytest.mark.db
def test_no_active_index_is_503(site: Site) -> None:
    response = site.ask()
    assert response.status_code == 503
    assert response.json() == {"error": "index not ready"}
    assert site.llm.prompts == []
    assert site.client.get("/api/agent/limits").json() == {"remaining": 8}


@pytest.mark.db
def test_an_index_from_another_model_is_503(ready: Site) -> None:
    ready.llm.embed_model = "other-embed"
    assert ready.ask().json() == {"error": "index not ready"}


@pytest.mark.db
def test_a_failing_model_is_503(ready: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object, **__: object) -> None:
        raise openai.APITimeoutError(request=httpx2.Request("POST", "https://gateway.example"))

    monkeypatch.setattr(ready.llm, "complete_json", fail)
    response = ready.ask()
    assert response.status_code == 503 and response.json() == {"error": "unavailable"}


@pytest.mark.db
def test_a_visitor_gets_the_answer_even_if_it_cannot_be_logged(
    ready: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        raise psycopg.OperationalError("disk full")

    monkeypatch.setattr(api, "log_qa", fail)
    assert ready.ask().status_code == 200


# ------------------------------------------------------------------------------------------ logs


@pytest.mark.db
def test_log_has_no_ip(ready: Site) -> None:
    ready.ask()

    def rows(table: str) -> str:
        return str(ready.db.execute(f"select * from {table}".encode()).fetchall())

    log, counters = rows("qa_log"), rows("rate_counters")
    assert "What is Net?" in log and "Net has Adam." in log and "/projects/net" in log
    assert IP not in log + counters and "Firefox" not in log + counters


@pytest.mark.db
def test_the_nightly_purge_deletes_old_logs(site: Site) -> None:
    db = site.db
    log_qa(db, QaEntry(question="old", answer={}, citations=[], latency_ms=1, tokens_in=1, tokens_out=1))
    db.execute("update qa_log set created_at = now() - interval '15 days'")
    log_qa(db, QaEntry(question="new", answer={}, citations=[], latency_ms=1, tokens_in=1, tokens_out=1))
    bump_rate(db, "k", datetime.now(UTC).date() - timedelta(days=5))
    response = site.client.post("/api/agent/cron/purge", headers={"authorization": "Bearer cron"})
    assert response.json() == {"qa_log": 1, "rate_counters": 1, "index_versions": 0}
    assert db.execute("select question from qa_log").fetchall() == [("new",)]


@pytest.mark.db
@pytest.mark.parametrize(
    ("secret", "sent"),
    [("cron", None), ("cron", "Bearer other"), ("cron", "cron"), (None, "Bearer None"), ("", "Bearer ")],
)
def test_purge_requires_cron_secret(site: Site, secret: str | None, sent: str | None) -> None:
    log_qa(site.db, QaEntry(question="old", answer={}, citations=[], latency_ms=1, tokens_in=1, tokens_out=1))
    site.db.execute("update qa_log set created_at = now() - interval '15 days'")
    app.dependency_overrides[api.get_settings] = lambda: replace(SETTINGS, cron_secret=secret)
    headers = {"authorization": sent} if sent is not None else {}
    assert site.client.post("/api/agent/cron/purge", headers=headers).status_code == 401
    assert site.db.execute("select count(*) from qa_log").fetchone() == (1,)


# ----------------------------------------------------------------------------------------- evals


@pytest.mark.db
def test_eval_runs_are_listed_without_cases_and_shown_one_by_one(site: Site) -> None:
    run = EvalRun(
        git_sha="abc",
        deployment_url="https://x",
        model="m",
        passed=True,
        summary={"n": 1},
        cases=[{"id": "c"}],
    )
    run_id = save_eval_run(site.db, run)
    [listed] = site.client.get("/api/agent/evals").json()
    assert listed["id"] == run_id and listed["passed"] is True and "cases" not in listed
    detail = site.client.get(f"/api/agent/evals/{run_id}").json()
    assert detail["cases"] == [{"id": "c"}] and detail["git_sha"] == "abc"
    assert site.client.get("/api/agent/evals/999").status_code == 404


def test_health() -> None:
    assert TestClient(app).get("/api/agent/health").json() == {"ok": True}
