# ask-pavle

A retrieval agent on my site, [pavlejosic.dev](https://pavlejosic.dev/#ask), that answers questions
about my work and cites a source for every line of its answer. It answers only from my project
write-ups, my CV data and public READMEs pinned to a commit. A check in code drops every answer line
without a valid citation, and when no line is left, the answer is "I don't know that from Pavle's
materials."

The site has a chat window for the agent and a page with
[the results of every eval run](https://pavlejosic.dev/projects/ask-pavle/evals).

This repository is a read-only mirror of the `agent/` folder of my site's repository, which is
private. It is updated automatically on every change there, so issues and pull requests are not
used here.

## How it is built

- `ask_pavle/content.py` and `ask_pavle/chunking.py` read the site's content and cut it into the
  passages the agent retrieves and cites.
- `ask_pavle/store.py` and `migrations/` hold the Postgres schema and the code that uses it: a
  versioned index that goes live only when it is complete, an embedding cache, a question log kept
  for 14 days, daily counters per visitor and eval runs.
- `ask_pavle/indexer.py` builds a version of the index: it downloads the READMEs at their pinned
  commits, embeds only the passages that changed (through Vercel AI Gateway, `ask_pavle/llm.py`) and
  refuses to activate a version that misses the CV, a project or a README.
- `ask_pavle/retrieval.py` finds the six passages an answer may use: it searches by meaning (pgvector)
  and by words (PostgreSQL full-text search) and merges both with reciprocal rank fusion.
- `ask_pavle/pipeline.py` takes one question from start to finish: a scope check that also rewrites a
  follow-up into a standalone question, the search, and an answer written line by line with a source
  on each line. The prompts are in `ask_pavle/prompts.py`.
- `ask_pavle/verify.py` drops every line that does not cite one of the passages found for the question,
  or that has a link, an email address, a number or a name with non-English letters that the cited
  passage does not have.
- `main.py` and `ask_pavle/api.py` are the FastAPI service, deployed on Vercel next to the site. It
  accepts questions only from the site's own pages, allows 8 a day per visitor and 100 in total, and
  logs questions and answers. A nightly job deletes the ones older than 14 days.
- `ask_pavle/guard.py` cleans the question and counts visitors without storing an IP address: a visitor
  is a hash with a key that changes every day.
- `evals/` asks the real agent 45 questions and checks the answers in code: expected facts, a citation on
  every line, "I don't know" where the materials say nothing, and refusals of off-topic questions, other
  languages and prompt injection. CI runs it on every change to the agent or the content. On main, a new
  index goes live only if it passes.
- `evals/judge.py` is a second model that reads each line next to the passage it cites, because code
  cannot tell whether one supports the other. In every run it first has to agree with at least 90% of the
  labels in `evals/labels.yaml`; if it does not, the run says that the judge was off.

## Stack

Python 3.12, uv, FastAPI, PostgreSQL with pgvector, pytest, ruff, mypy.

## Tests

```sh
uv sync
uv run pytest
```

The database tests need Postgres with pgvector and are skipped without it:

```sh
docker run -d --rm -p 54329:5432 -e POSTGRES_PASSWORD=pg pgvector/pgvector:pg17
TEST_DATABASE_URL=postgresql://postgres:pg@localhost:54329/postgres uv run pytest
```

The evals call real models, so they need a [Vercel AI Gateway](https://vercel.com/ai-gateway) key, and
they need the site's content:

```sh
CONTENT_DIR=... DATABASE_URL=... AI_GATEWAY_API_KEY=... uv run python -m evals.run
AI_GATEWAY_API_KEY=... uv run python -m evals.judge   # only how well the judge agrees with the labels
```

The tests that read the site's `content/` folder, and the one that checks that the banned-word list
matches the site's copy, are skipped here too. The site's repository runs every test in CI.
