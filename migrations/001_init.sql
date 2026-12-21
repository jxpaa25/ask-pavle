-- ask-pavle: versioned index, embedding cache, question log, rate counters, eval runs.

create extension if not exists vector;

-- One index build. Only a complete version can become active (see store.activate), and only one
-- version is active at a time: answers read from it while a new one is being built.
create table index_versions (
  id serial primary key,
  created_at timestamptz not null default now(),
  content_sha text not null,
  embed_model text not null,
  dims int not null,
  chunk_count int not null,
  active boolean not null default false
);
create unique index index_versions_one_active on index_versions (active) where active;

create table chunks (
  version_id int not null references index_versions (id) on delete cascade,
  id text not null,
  source text not null,
  title text not null,
  text text not null,
  url text not null,
  tsv tsvector generated always as (to_tsvector('english', title || ' ' || text)) stored,
  embedding vector(1536) not null,
  primary key (version_id, id)
);
create index chunks_tsv on chunks using gin (tsv);
create index chunks_embedding on chunks using hnsw (embedding vector_cosine_ops);

-- Embeddings by text hash and model, so an unchanged chunk is never embedded twice.
create table embed_cache (
  chunk_hash text not null,
  model text not null,
  embedding vector(1536) not null,
  primary key (chunk_hash, model)
);

-- Questions and answers, kept 14 days (store.purge). No IP address is ever stored.
create table qa_log (
  id bigserial primary key,
  created_at timestamptz not null default now(),
  question text not null,
  answer jsonb not null,
  citations jsonb not null,
  latency_ms int not null,
  tokens_in int not null,
  tokens_out int not null
);
create index qa_log_created_at on qa_log (created_at);

-- Questions per visitor key (a salted daily hash) and per day, kept 2 days.
create table rate_counters (
  key text not null,
  day date not null,
  count int not null default 0,
  primary key (key, day)
);

create table eval_runs (
  id serial primary key,
  created_at timestamptz not null default now(),
  git_sha text not null,
  deployment_url text not null,
  model text not null,
  passed boolean not null,
  summary jsonb not null,
  cases jsonb not null
);
