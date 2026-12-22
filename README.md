# ask-pavle

A retrieval agent for my site, [pavlejosic.dev](https://pavlejosic.dev), that will answer questions
about my work and cite a source for every line of its answer. It will answer only from my project
write-ups, my CV data and public READMEs pinned to a commit. A check in code will drop every answer
line without a valid citation, and when no line is left, the answer will be "I don't know that from
Pavle's materials."

This repository is a read-only mirror of the `agent/` folder of my site's repository, which is
private. It is updated automatically on every change there, so issues and pull requests are not
used here.

## Status

In build. Done so far:

- `ask_pavle/content.py` and `ask_pavle/chunking.py` read the site's content and cut it into the
  passages the agent will retrieve and cite.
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
- `main.py` is the FastAPI app, deployed as a Vercel service next to the site. For now it serves
  only a health check.

Next come the public endpoint with its rate limits, and evals that run in CI and are published on the
site.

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

The tests that read the site's `content/` folder, and the one that checks that the banned-word list
matches the site's copy, are skipped here too. The site's repository runs every test in CI.
