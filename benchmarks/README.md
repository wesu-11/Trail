# Trail benchmark suite

Reproducible, offline benchmarks for the current Trail architecture
(in-process ingestion worker + shared MiniLM embedder + pgvector PostgreSQL).
They complement the pytest suites; they are not part of the default test run.

## What is measured

| Section | Measures |
|---|---|
| `environment` | Python/platform, CPU count, torch threads, cgroup limit/current/peak, RSS/PSS |
| `cold_start` | import of `app.main`, import of `rag.services`, MiniLM load + warm-up (fresh subprocesses) |
| `embedding` | warm batch embedding throughput, single query, exact tokenizer vs heuristic |
| `ingestion` | real PDF extraction/structure/chunk/embed stages for a 2-page and a 20-page PDF, plus PSS after six repeated ingests |
| `database` | pgvector retrieval p50/p95 (full retriever vs exact SQL vs query embedding) and pool status |
| `context_validation_repair` | context build (real tokenizer), citation validation, repair prompt/merge |
| `api` | `POST /search` and `POST /ask` p50/p95 through the FastAPI app (mock generator: excludes Gemini network time) |
| `concurrency` | Search/Ask latency and pool high-water mark, idle vs during two concurrent ingestions |

Every section records the cgroup CPU `usage_usec`, throttling counters, and
memory current/peak.

## Prerequisites

- Repository virtualenv with backend and RAG dependencies installed.
- MiniLM weights already cached (no download is attempted by the benchmark;
  the first run of any test suite or app warms the cache).
- PostgreSQL with pgvector for the database/API/concurrency sections. A
  disposable local database is mandatory.

The suite **drops and recreates the schema** of `--database-url`. It defaults to
`TRAIL_BENCH_DATABASE_URL` or `postgresql+psycopg://trail@127.0.0.1:55432/trail_test`
and must never be pointed at production Supabase or any shared database.

Example disposable cluster:

```bash
# Create an isolated temporary PostgreSQL cluster for benchmarking.
PG_TMP="$(mktemp -d "${TMPDIR:-/tmp}/trail-bench-pg.XXXXXX")"
mkdir -p "$PG_TMP/data" "$PG_TMP/socket"

initdb -D "$PG_TMP/data" -A trust -U trail

pg_ctl -D "$PG_TMP/data" \
  -o "-p 55432 -k $PG_TMP/socket -h 127.0.0.1" \
  -l "$PG_TMP/postgres.log" start

createdb -h 127.0.0.1 -p 55432 -U trail trail_test

psql -h 127.0.0.1 -p 55432 -U trail -d trail_test \
  -c "CREATE EXTENSION IF NOT EXISTS vector"
```

After benchmarking, stop and remove the temporary cluster:

```bash
pg_ctl -D "$PG_TMP/data" stop
rm -rf "$PG_TMP"
```

## Running

Plain (CPU/embedding/ingestion only):

```bash
.venv/bin/python benchmarks/run_benchmarks.py --skip-db --output /tmp/bench-cpu.json
```

Full suite:

```bash
.venv/bin/python benchmarks/run_benchmarks.py \
  --database-url postgresql+psycopg://trail@127.0.0.1:55432/trail_test \
  --output /tmp/bench.json
```

### Under the Railway-shaped cgroup (recommended)

A genuine 1 GiB memory cap, swap disabled, 2 CPUs, and 2-CPU affinity so torch
selects 2 compute threads (a CPU quota alone does not change affinity):

```bash
systemd-run --scope --quiet \
  -p MemoryMax=1G -p MemorySwapMax=0 -p CPUQuota=200% -- \
  taskset -c 0,1 .venv/bin/python benchmarks/run_benchmarks.py \
  --database-url postgresql+psycopg://trail@127.0.0.1:55432/trail_test \
  --output /tmp/bench-capped.json
```

PostgreSQL stays outside the measured cgroup (the benchmark process tree is
what Railway runs). Verify the limit inside the run: the output's
`environment.cgroup.memory_max` must be `1073741824`.

## Reading the output

- `sections.<name>.cpu.usage_usec_delta` / `throttled_usec_delta`: CPU consumed
  and throttled time for that section.
- `sections.<name>.memory.cgroup_peak_after_bytes`: kernel peak for the whole
  scope so far (cumulative; use a fresh scope per scenario).
- `sections.<name>.memory.pss_after_kb`: process PSS decomposition only.
  PSS apportions shared pages and excludes page cache, so it can differ from
  (and even exceed) cgroup `memory.current`; never use it as container usage.
- `sections.ingestion.pss_after_each_repeat_kb`: repeated-ingestion growth
  (allocator retention is expected; a monotonic slope is what to watch).
- `sections.concurrency.*`: idle vs during-ingestion latency and the observed
  pool high-water mark.

## Limitations (do not overclaim)

- Gemini network latency, retries and token usage are **not** measured: the
  API section uses a mock generator. Use the provider-injection tests
  (`rag/tests/test_gemini_resilience.py`) for failure behavior, and a staging
  deployment for real provider latency.
- `TestClient` is in-process ASGI, not a real HTTP/TCP stack; it excludes
  network time. Concurrency latency uses the service layer directly.
- The 36-question evaluation dataset still has `needs_review` labels and is
  not a gold-standard retrieval or answer-quality benchmark.
- Local cgroup results do not establish production readiness on their own:
  Railway host speed, real PDFs, real Gemini, Supabase pooler behavior and a
  long soak can only be validated in staging.
