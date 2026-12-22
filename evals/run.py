"""Asks the real agent every question in cases.yaml and checks the answers.

    uv run python -m evals.run                    build an index version and test it
    uv run python -m evals.run --version-id 7     test version 7
    uv run python -m evals.run --release ...      what CI runs on main: also save the results and, if
                                                  they pass, start answering from the tested version

Exits with 1 when the suite does not pass. Needs DATABASE_URL and AI_GATEWAY_API_KEY.
"""

import argparse
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import psycopg

from ask_pavle import store
from ask_pavle.config import CONTENT_DIR, chat_model, embed_model
from ask_pavle.indexer import activate_version, build_index
from ask_pavle.llm import LLM, GatewayLLM
from ask_pavle.pipeline import CitedLine, ask

from .checks import Case, CaseResult, by_kind, check, load_cases, p95, suite_problems
from .judge import JUDGE_MODEL, load_labels, review, with_title

WORKERS = 4
Connect = Callable[[], AbstractContextManager[psycopg.Connection]]


def _corpus(conn: psycopg.Connection, version_id: int) -> str:
    rows = conn.execute("select text, url from chunks where version_id = %s", (version_id,)).fetchall()
    return "\n".join(f"{text}\n{url}" for text, url in rows)


def _run_case(connect: Connect, llm: LLM, case: Case, version_id: int, corpus: str) -> CaseResult:
    started = time.monotonic()
    try:
        with connect() as conn:
            answer = ask(conn, llm, case.question, case.history, version_id)
        problems = check(case, answer, corpus)
    except Exception as error:  # one broken case must not hide the results of the others
        answer, problems = None, [f"error: {type(error).__name__}"]
    latency_ms = round((time.monotonic() - started) * 1000)
    return CaseResult(case=case, problems=problems, latency_ms=latency_ms, answer=answer)


def _cited(line: CitedLine) -> tuple[str, str]:
    """What the judge is asked about."""
    return line.text, with_title(line.title, line.passage)


def _record(r: CaseResult, verdicts: Mapping[tuple[str, str], bool]) -> dict[str, Any]:
    """One case as it is saved and shown on the site, with the judge's verdicts if there are any."""
    lines = [
        {"text": line.text, "n": line.n, "title": line.title, "url": line.url}
        | ({"supported": verdicts[_cited(line)]} if verdicts else {})
        for line in (r.answer.lines if r.answer else [])
    ]
    return {
        "id": r.case.id,
        "kind": r.case.kind,
        "history": [{"q": turn.q, "a": turn.a} for turn in r.case.history],
        "question": r.case.question,
        "passed": not r.problems,
        "problems": r.problems,
        "lines": lines,
        "message": r.answer.message if r.answer else None,
        "latency_ms": r.latency_ms,
    }


def evaluate(
    connect: Connect,
    llm: LLM,
    cases: Sequence[Case],
    version_id: int,
    *,
    model: str,
    judge_llm: LLM | None = None,
    git_sha: str = "",
    inputs: str = "",
    workers: int = WORKERS,
) -> store.EvalRun:
    with connect() as conn:
        corpus = _corpus(conn, version_id)
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda case: _run_case(connect, llm, case, version_id, corpus), cases))
    lines = [_cited(line) for r in results if r.answer for line in r.answer.lines]
    reviewed = review(judge_llm, load_labels(), lines) if judge_llm else "not asked"
    verdicts = [] if isinstance(reviewed, str) else reviewed.verdicts
    problems = suite_problems(results, verdicts)
    latencies = [r.latency_ms for r in results]
    usages = [r.answer.usage for r in results if r.answer]
    summary = {
        "inputs": inputs,
        "by_kind": by_kind(results),
        "problems": problems,
        "p50_ms": sorted(latencies)[len(latencies) // 2],
        "p95_ms": p95(latencies),
        "tokens_in": sum(u.tokens_in for u in usages),
        "tokens_out": sum(u.tokens_out for u in usages),
    }
    if isinstance(reviewed, str):
        summary |= {"judge": "off", "judge_off": reviewed}
    else:
        summary["judge"] = {
            "model": JUDGE_MODEL,
            "agreement": round(reviewed.agreement, 2),
            "labels": reviewed.labels,
            "supported": [sum(verdicts), len(verdicts)],
        }
    by_line = dict(zip(lines, verdicts, strict=False))  # empty if the judge does not count
    return store.EvalRun(
        git_sha=git_sha,
        deployment_url="",
        model=model,
        passed=not problems,
        summary=summary,
        cases=[_record(r, by_line) for r in results],
    )


def already_live(conn: psycopg.Connection, inputs: str) -> bool:
    """Whether the last run that passed, and so went live, tested exactly these inputs.

    `inputs` identifies the agent's code and the content. An older passing run does not count: the
    index has changed since.
    """
    last = next((run for run in store.list_eval_runs(conn, 100) if run.passed), None)
    return bool(inputs) and last is not None and last.summary.get("inputs") == inputs


def release(conn: psycopg.Connection, run: store.EvalRun, version_id: int, content_dir: Path) -> None:
    """Saves the results, good or bad, and puts a passing version live."""
    store.save_eval_run(conn, run)
    if run.passed:
        activate_version(conn, content_dir, version_id)


def report(run: store.EvalRun) -> str:
    lines = [f"{'ok  ' if c['passed'] else 'FAIL'} {c['latency_ms']:>6} ms  {c['id']}" for c in run.cases]
    for case in run.cases:
        if not case["passed"]:
            answer = " | ".join(line["text"] for line in case["lines"]) or case["message"]
            lines += [
                f"\n{case['id']}: {case['question']}",
                f"  {'; '.join(case['problems'])}",
                f"  > {answer}",
            ]
    s = run.summary
    totals = ", ".join(f"{kind} {ok}/{n}" for kind, (ok, n) in s["by_kind"].items())
    lines.append(f"\n{run.model}: {totals}")
    lines.append(
        f"p50 {s['p50_ms']} ms, p95 {s['p95_ms']} ms, tokens {s['tokens_in']} in and {s['tokens_out']} out"
    )
    lines += [
        f"no support: {line['text']} [{line['title']}]"
        for case in run.cases
        for line in case["lines"]
        if line.get("supported") is False
    ]
    if s["judge"] == "off":
        lines.append(f"judge off: {s['judge_off']}")
    else:
        judge = s["judge"]
        lines.append(
            f"judge {judge['model']} agrees with {judge['agreement']:.0%} of {judge['labels']} labels, "
            f"supported lines {judge['supported'][0]}/{judge['supported'][1]}"
        )
    lines.append("PASSED" if run.passed else f"NOT PASSED: {'; '.join(s['problems'])}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.run", description="Runs the ask-pavle evals.")
    parser.add_argument("--version-id", type=int, metavar="N", help="test version N instead of a new one")
    parser.add_argument("--model", default=chat_model(), help="the chat model to test")
    parser.add_argument("--release", action="store_true", help="save the run and put a passing index live")
    parser.add_argument("--git-sha", default="", help="the tested commit, saved with the run")
    parser.add_argument("--inputs", default="", help="identifies code and content; tested only once")
    args = parser.parse_args(argv)
    if args.release and args.model != chat_model():
        parser.error("--release tests the agent's own model, so it cannot go with --model")

    url = os.environ["DATABASE_URL"]
    key = os.environ["AI_GATEWAY_API_KEY"]
    llm = GatewayLLM(key, chat_model=args.model, embed_model=embed_model())
    # Always the same judge, whichever model is tested.
    judge_llm = GatewayLLM(key, chat_model=JUDGE_MODEL, embed_model=embed_model())
    with psycopg.connect(url, autocommit=True) as conn:
        store.migrate(conn)
        store.connect_ready(conn)
        if args.release and already_live(conn, args.inputs):
            print("The agent and the content did not change since the last run that passed.")
            return 0
        version_id = args.version_id or build_index(conn, llm, CONTENT_DIR, activate=False)
        run = evaluate(
            lambda: store.connect(url),
            llm,
            load_cases(),
            version_id,
            model=args.model,
            judge_llm=judge_llm,
            git_sha=args.git_sha,
            inputs=args.inputs,
        )
        print(report(run))
        if args.release:
            release(conn, run, version_id, CONTENT_DIR)
    return 0 if run.passed else 1


if __name__ == "__main__":
    sys.exit(main())
