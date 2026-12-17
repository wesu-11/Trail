# Trail Architecture Decisions (Single-Paper Baseline)

Status: approved baseline for implementation. This record explains why the core stack and boundaries are what they are, what is frozen, what is deferred, and what remains as execution choices. It complements `system-design.md` (schemas and API contracts) and `rag-pipeline.md` (RAG stages). The architecture is ready for the contract-and-fixture phase; remaining items are fixture data, exact model/version names, timeout budgets, and backup/restore details, not changes to the core boundaries.

## 1. How to use this document

Each decision has a chosen option, the main alternative, the reason, and a revisit trigger. The first version is deliberately small: a complete single-paper workflow that can be evaluated, not a platform that anticipates every scale or feature.

The project brief has fixed these scope decisions: arXiv discovery with explicit paper selection; single-user local/portfolio use; single-paper RAG for the first version; text, abstracts, section structure, and basic citations, with tables/figures/equations and citation graphs deferred; local Sentence Transformers embeddings; and an interchangeable LLM interface with Gemini and OpenRouter as examples. The contract phase fixed the remaining model choices: `all-MiniLM-L6-v2` initially, Gemini initially, embeddings loaded inside the FastAPI process, references stored and displayed, an initial corpus of 3 to 5 papers, local PostgreSQL with pgvector preferably through Docker, manual backups, and synchronous ingestion with a loading indicator, measured processing time, and safe timeout/failure handling.

## 2. Decision summary

| ID | Decision | Core or later | Main alternative | Revisit trigger |
|---|---|---|---|---|
| D001 | Modular monolith with one API process; no worker or queue | Core | Microservices, worker/queue architecture | Ingestion consistently exceeds request limits or throughput grows |
| D002 | Python 3.14 with FastAPI/Pydantic, locked dependencies | Core | Django, Litestar, Node/NestJS | A framework need such as admin/auth or a TypeScript-only team dominates |
| D003 | React + TypeScript + Vite single-page frontend | Core | Next.js, SvelteKit, server-rendered app | Public SEO/content or server-side product needs appear |
| D004 | PostgreSQL with pgvector, 384-dimensional vectors, exact search in production; retain HNSW as an unapplied future optimization | Core | Qdrant, Milvus, Weaviate, SQLite | Corpus growth and measurements show exact retrieval is a bottleneck; see [semantic search validation](semantic-search-validation.md) |
| D005 | Local Sentence Transformers embeddings; `all-MiniLM-L6-v2` initially; `bge-small-en-v1.5` as benchmark alternative | Core | Hosted embeddings; larger local model | Local speed/quality is insufficient, or privacy/cost favors a hosted model |
| D006 | LLM through a provider-independent interface; Gemini initially, OpenRouter as alternative | Core | Hard-coded provider; local open-weight LLM | Cost, privacy, offline, or quality requirements favor another option |
| D007 | Explicit modular RAG pipeline, no heavy framework | Core | LangChain, LlamaIndex | A specific primitive saves substantial effort without hiding behavior |
| D008 | No separate vector database in core | Core | Qdrant, Milvus, Weaviate | pgvector cannot meet a concrete scale or feature requirement |
| D009 | Synchronous ingestion inside the API request; no jobs/worker/queue; loading indicator and measured time | Core | Background job, Celery/Redis, BackgroundTasks | Ingestion consistently exceeds request limits or throughput grows |
| D010 | Semantic retrieval only, one paper, no reranker | Core | Hybrid lexical+dense, cross-encoder/LLM reranker | Evaluation shows exact-term or ranking failures that matter |
| D011 | Basic citation validation: retrieved ID plus quote match; page numbers enriched from metadata, not model output | Core | Entailment/NLI, LLM judge, regeneration | Misattribution or unsupported claims appear in evaluation |
| D012 | Single-paper question answering in the core; multi-paper later | Core | Full multi-paper system from the start | Users consistently need evidence across multiple papers |
| D013 | arXiv PDF-only; text/abstract/sections/basic references; no special table/figure/equation handling | Core | HTML/LaTeX parsers, structured table/figure/equation extraction | Extraction quality or user demand justifies another format or structure |
| D014 | Single-user, no authentication | Core | Full auth/multi-tenancy | Public deployment or multiple users/private documents appear |
| D015 | Non-streaming answers; custom evaluation with a 30-question set and manual review | Core | Streaming, RAGAS/TruLens/ARES, large benchmark | Latency/UX or scale/calibration needs justify the change |
| D016 | Python 3.14 with pinned dependencies and a 3.13 fallback | Core | Python 3.13 only | A dependency lacks reliable 3.14 artifacts or support |
| D017 | Local-first development; simple deployment later, no Kubernetes or object storage | Core deployment later | Managed platform, Kubernetes, object storage | Real users, scale, compliance, or deployment requirements appear |
| D018 | References are stored as document metadata and displayed in a basic References section | Core | Store only for future use; advanced bibliography management | A richer citation-graph or reference-management need appears |
| D019 | Initial corpus is 3 to 5 research papers, evaluated with a 30-question set | Core | 10 to 20 papers and 30 to 50 questions | The corpus grows beyond the pilot or evaluation needs more coverage |

## 3. Recommended stack

### 3.1 Backend language and runtime

Choice: Python 3.14, managed with uv and locked dependencies. Use Python 3.13 if a required dependency lacks reliable support.

Responsibility: API, application services, ingestion/processing, RAG pipeline, and evaluation CLI.

Why: Python has the strongest ecosystem for PDF parsing, local embeddings, vector search, and LLM integrations. FastAPI provides async HTTP handling, OpenAPI documentation, and Pydantic validation.

Alternatives: Django (admin/auth/ORM heavy, less natural for async ML), Litestar (capable, smaller ecosystem), Node/NestJS (good if the team wants TypeScript only, but adds an ML bridge).

Compatibility: the core uses a local embedding model and an LLM API, so it does need a local machine-learning runtime for embeddings. Verify `sentence-transformers` and PyTorch artifacts for Python 3.14; the compatibility check below shows current releases have suitable wheels. Pin versions and run a smoke test after locking.

Needed immediately: yes.

### 3.2 Web framework: FastAPI

Choice: FastAPI with Pydantic models and automatic OpenAPI.

Responsibility: HTTP endpoints, validation, serialization, errors, CORS, docs, dependency injection.

Why: fits a JSON API, supports async upstream calls, and generates the frontend contract. Pydantic makes required/optional fields explicit.

Alternatives: Django REST Framework (mature, admin/auth heavy), Litestar (nice API, smaller ecosystem), Express/NestJS (TypeScript-only alternative, not the chosen language).

Compatibility: use Pydantic v2 and a compatible FastAPI version. Choose async or synchronous database access consistently. FastAPI can run sync endpoints in a threadpool, but mixing async routes with blocking DB calls can hurt performance. Keep the ingestion flow consistent with the chosen model.

Needed immediately: yes.

### 3.3 ORM and migrations: SQLAlchemy and Alembic

Choice: SQLAlchemy 2.x with Alembic.

Responsibility: models, queries, transactions, schema evolution.

Why: mature and flexible; Alembic makes schema changes reproducible. Raw SQL is fine for the vector query, but an ORM reduces relational boilerplate.

Alternatives: raw SQL with psycopg, Django ORM if Django were chosen, Prisma only for a TypeScript stack.

Compatibility: choose async/sync consistently. The pgvector vector type needs a compatible SQLAlchemy type/dialect or custom type. Test the cosine-similarity query. The vector dimension must match the embedding model.

Needed immediately: yes.

### 3.4 Database: PostgreSQL with pgvector

Choice: PostgreSQL 16+ with pgvector, preferably through Docker for PostgreSQL, a 384-dimensional vector column, and exact search initially.

Responsibility: papers, documents, chunks, vectors, queries, answers, citations, and basic references.

Why: one database provides relational integrity, transactions, backups, and a single source of truth. pgvector adds similarity search without a second datastore. Exact search is simple and accurate at pilot scale. Docker is a local convenience for PostgreSQL; the API and frontend can run outside containers during development.

Alternatives: Qdrant, Milvus, Weaviate; SQLite with sqlite-vec for a prototype; a relational database without vectors, which fails semantic retrieval.

Compatibility: the pgvector extension must be available in the database. A local PostgreSQL instance is not installed in the current environment, so set one up locally before implementation. The vector dimension must match the model. Add HNSW later only if needed. Changing model/dimension requires reindex/reindex planning. Manual `pg_dump` backups and a restore test are required.

Needed immediately: yes.

### 3.5 PostgreSQL driver: psycopg 3

Choice: psycopg 3 through SQLAlchemy or directly for special queries.

Responsibility: PostgreSQL connectivity and parameters.

Why: current and supports modern PostgreSQL. SQLAlchemy can use it as the driver.

Alternatives: psycopg2, asyncpg, raw drivers.

Compatibility: choose sync/async consistently. Verify the binary/libpq variant on the target platform. Do not mix drivers unnecessarily.

Needed immediately: yes, unless another driver/ORM combination is already chosen.

### 3.6 Embeddings: local Sentence Transformers with all-MiniLM-L6-v2

Choice: `all-MiniLM-L6-v2` initially, loaded inside the FastAPI process. `BAAI/bge-small-en-v1.5` is the alternative to benchmark later. Both are commonly around 384 dimensions; verify the chosen model card and use that dimension.

Responsibility: convert chunk text and questions into vectors locally.

Why: matches the free/low-cost preference, avoids per-token embedding fees, keeps text local, and runs on CPU for a small model. It is a good fit for a single-user portfolio project. Loading inside the API process is simpler for the first version and guarantees that indexing and query embedding use the same model instance.

Alternatives: hosted embeddings (fast/low ops, per-token cost and vendor terms), larger local models (better quality, heavier/slower), a separate embedding process (cleaner separation, but unnecessary for one user and one small model).

Compatibility: `sentence-transformers` depends on PyTorch; verify Python 3.14 wheels. The model may download on first use, so plan disk space and network access. The model must be pinned. Define query/document conventions from the model card. The database dimension must match. A hosted embedding provider can be added later behind the same interface. Model version, revision/fingerprint, dimension, normalization, and index version must be recorded.

Needed immediately: yes. Hosted embeddings are not the default. The separate embedding process is not needed.

### 3.7 LLM: provider-independent interface, Gemini initially

Choice: an `LLMProvider` interface with adapters for Gemini initially and OpenRouter as an alternative. The core does not hard-code a provider. Configuration selects provider/model; API keys come from environment/secret storage. Start with a free or low-cost option based on current pricing, rate limits, and data terms.

Responsibility: generate a structured answer with claims and citations from the assembled context.

Why: the project should not be locked to one vendor. An interface lets the core keep prompt/context construction and validation stable while adapters handle provider differences. Gemini is the initial provider; OpenRouter is an alternative.

Alternatives: one hard-coded provider (simpler, but less flexible), a local open-weight LLM (privacy/control, but hardware/speed concerns), multi-provider routing (later, for cost/availability).

Compatibility: verify structured-output support, context length, rate limits, pricing, model deprecation, and data retention/privacy terms. If a provider cannot enforce a schema, the adapter can prompt for JSON and parse it, but the core must still validate strictly. Pin provider/model/prompt versions. Do not hard-code a model likely to disappear.

Needed immediately: yes, with at least one configured provider and a fake for tests. The OpenRouter adapter can follow if needed.

### 3.8 HTTP client

Choice: httpx for arXiv, embedding model, and LLM provider calls, with timeouts and bounded retries.

Responsibility: HTTP requests, connection handling, error mapping.

Why: explicit timeouts and sync/async support; avoid undocumented default retries.

Alternatives: requests, aiohttp, provider SDK clients.

Compatibility: choose sync/async consistently. Retry transient errors only. Set timeouts. Do not retry non-idempotent work without idempotency keys.

Needed immediately: yes.

### 3.9 Document parsing: PDF

Choice: pdfplumber as the primary PDF parser, pypdf as a fallback for simple cases.

Responsibility: extract text, abstract, section headings, page/character offsets, and a basic reference list.

Why: both are permissive-license options with reasonable extraction. Keeping the parser simple avoids a late licensing or complexity problem.

Alternatives: PyMuPDF (fast/strong, but AGPL/commercial), Camelot/specialized table extractors (not core), OCR (scanned documents, later), HTML/LaTeX parsers (later/supplementary).

Compatibility: check licenses before choosing PyMuPDF for a distributed app. PDF quality varies; scanned/encrypted PDFs may fail. Tables/figures/equations are not specially handled in the first version. Store parser/version and quality flags. Test two-column papers and low-text PDFs.

Needed immediately: yes for PDF. HTML/LaTeX are later or supplementary.

### 3.10 Chunking: custom simple implementation

Choice: a small, explicit section-aware chunker.

Responsibility: split text into 512-token-maximum chunks with metadata and deterministic IDs.

Why: testable and explainable; avoids hiding behavior in a framework and makes token limits, overlap, and exclusions explicit.

Alternatives: LangChain/LlamaIndex splitters (convenient but framework coupling/less control), semantic chunking (extra model/complexity), parent-child chunking (later).

Compatibility: define the tokenizer or approximation. Use consistent normalization and a chunking version. Keep exact text for quote verification. Exclude references. Do not split tables/figures/equations as if they were structured content; the scope excludes them.

Needed immediately: yes.

### 3.11 RAG framework: none in core

Choice: implement the pipeline explicitly with small modules and interfaces.

Responsibility: ingestion, retrieval, context, generation, validation, and evaluation orchestration.

Why: the project's value is retrieval quality, citation behavior, and evaluation. Explicit code is easier to debug, test, and explain than a framework abstraction. It also supports multiple agents and fakes.

Alternatives: LangChain/LlamaIndex (faster prototyping, more abstraction/lock-in; useful only for a narrow primitive later). Do not mix frameworks.

Compatibility: if a framework is added later, isolate it behind the project interfaces.

Needed immediately: no.

### 3.12 Vector search: pgvector exact search

Choice: cosine similarity in PostgreSQL/pgvector, exact search initially.

Responsibility: find similar chunks from one paper.

Why: exact search is simple, deterministic, and accurate at pilot scale. It avoids ANN tuning and recall surprises.

Alternatives: pgvector HNSW/IVFFlat, a dedicated vector database, in-memory brute force for tiny data.

Compatibility: dimension and distance operator must be consistent. Add an index only after measurements. Filter by paper ID. Benchmark if the corpus grows.

Needed immediately: yes, with exact search.

### 3.13 Frontend: React, TypeScript, Vite

Choice: React + TypeScript + Vite, TanStack Query for server state, Tailwind for styling.

Responsibility: discovery, library, references, single-paper search, ask, citations, errors.

Why: a single-page app fits a local tool; TypeScript catches contract drift; Vite is simple; TanStack Query handles server-state behavior; Tailwind speeds UI construction.

Alternatives: Next.js (SSR/SEO/full-stack, more complexity), SvelteKit (nice DX, smaller ecosystem here), plain JavaScript (less type safety), desktop app (not required).

Compatibility: use a supported Node version and lock dependencies. Configure CORS for development. Generate TypeScript types from OpenAPI or keep the client contract tight. Handle loading, empty, error, insufficient-evidence, and partial-answer states. No streaming. The add/ask request can take time, so the UI needs an elapsed-time and retry treatment, especially for synchronous ingestion.

Needed immediately: yes, optionally against mocks while contracts are frozen.

### 3.14 Testing and quality: pytest and Ruff

Choice: pytest, Ruff, contract/schema tests; optional type checking later.

Responsibility: unit, contract, integration, and evaluation-harness tests.

Why: multiple modules and external model calls need contract protection. Deterministic fakes are essential.

Alternatives: unittest (more boilerplate), Vitest/Jest for frontend, mypy/pyright (optional), early full CI (useful but not required for the first slice).

Compatibility: mock external APIs in unit tests; use real integration tests sparingly. Pin test dependencies. Do not let unit tests call paid APIs by default.

Needed immediately: yes for core logic/contracts.

### 3.15 Ingestion: synchronous, measured, with safe failure

Choice: run ingestion inside the API request. No job table, worker process, broker, or background status polling. Use a loading indicator, return measured processing time, and handle timeouts/failures safely.

Responsibility: acquire, extract, preprocess, chunk, embed, store, and mark ready/failed in one use case.

Why: one user, one paper at a time, and a local/portfolio project do not justify a queue. A worker adds a process, claim logic, retries, and operational complexity. The user can see a loading state and elapsed time. If ingestion becomes too slow or throughput grows, add a job/worker later.

Alternatives: synchronous (simplest, but long requests), Celery/ARQ/Redis (more capable, more moving parts), FastAPI BackgroundTasks (not durable/reliable for this), dedicated queue (overkill).

Compatibility: set client/server request expectations and a loading state. Make adding idempotent: ready papers return current state, failed papers are reprocessed, and duplicate chunks are prevented. Use transactions and cleanup so failed partial work does not remain. Enforce an ingestion deadline, return `processing_time_ms`, and distinguish timeout, provider/network failure, extraction failure, and embedding failure. If a request times out, reprocessing must be safe through the idempotent rules and cleanup. If a process crashes while processing, use a processing timestamp/lease so a retry after a defined stale period can take over.

Needed immediately: yes, in synchronous form.

### 3.16 Deployment: local first, simple later

Choice: run locally with API, frontend, PostgreSQL, and local model files. Later, a simple single-host or managed deployment. No Kubernetes or object storage in the core.

Responsibility: running the application.

Why: the project is a local/portfolio project. Local development is sufficient to prove the architecture. Simple deployment avoids unnecessary infrastructure.

Alternatives: Docker Compose locally, single VM, managed platform, serverless (poor fit for long ingestion/vectors), Kubernetes (overkill).

Compatibility: Docker and PostgreSQL are not installed in the current environment; plan for local PostgreSQL, preferably through Docker, and a local data directory. Containerize only when deploying. Secrets belong in environment/secret storage. Back up PostgreSQL with manual `pg_dump` and test a restore. Back up or document re-downloadability of the PDF data directory.

Needed immediately: local run. Production deployment later.

## 4. Compatibility check

These checks use PyPI metadata for current releases. They are not an installation test. Lock versions and run an import/smoke test before relying on them.

- FastAPI 0.168.0 requires Python >= 3.11; pure Python.
- SQLAlchemy 2.1.10 requires Python >= 3.11; cp314 wheels.
- pgvector 0.5.1 requires Python >= 3.10; pure-Python client.
- pdfplumber 0.11.11 requires Python >= 3.8; pure Python with pdfminer.six.
- pypdf 7.3.1 requires Python >= 3.10; pure Python.
- httpx 0.29.0 requires Python >= 3.10; pure Python.
- psycopg 3.3.10 requires Python >= 3.10; pure-Python wheel in the checked release. Verify the binary/libpq variant for deployment.
- uvicorn 0.56.0 requires Python >= 3.11; pure Python.
- pytest 9.2.0 requires Python >= 3.10; pure Python.
- Ruff 0.17.7 requires Python >= 3.7; tool package.
- sentence-transformers 6.3.0 requires Python >= 3.10; pure Python, with torch as a heavy dependency.
- torch 2.15.0 requires Python >= 3.11; cp314 wheels.

Conclusion: Python 3.14 is viable for the core stack with current releases. Pin versions, isolate the environment, and smoke-test. If a dependency lacks 3.14 support, use 3.13 rather than forcing an unsupported combination.

Installation concerns: PostgreSQL and pgvector are server-side dependencies; a local PostgreSQL instance must be prepared, preferably through Docker for PostgreSQL. The embedding model may download on first use; plan disk/network. LLM provider access needs keys/network and a chosen free/cheap tier. The frontend needs Node and a package manager. No framework initialization is performed as part of this documentation.

## 5. Contract phase outcome and frozen decisions

The contract-and-fixture phase is complete for the architecture: schemas, Python interfaces, API shapes, error/idempotency rules, citation validation, embedding versioning, fixture proposals, and evaluation design are documented in `system-design.md` and `rag-pipeline.md`.

Frozen decisions:

1. Embedding model: `all-MiniLM-L6-v2` initially; `bge-small-en-v1.5` as a later benchmark alternative. The model loads inside the FastAPI process.
2. LLM: Gemini initially; OpenRouter as an alternative; the provider interface remains interchangeable.
3. References: extracted references are stored as document metadata and displayed in a basic References section.
4. Initial corpus: 3 to 5 research papers, evaluated with a 30-question set.
5. Database: local PostgreSQL with pgvector, preferably through Docker for PostgreSQL; manual `pg_dump` backups.
6. Ingestion: synchronous with a loading indicator, measured processing time, and safe timeout/failure handling.
7. Scope: single-paper search and Q&A, arXiv PDF-only, English text/abstract/section/basic references, semantic-only retrieval, basic ID/quote citation validation, no streaming, single user/no auth.

Remaining unresolved execution choices:

- Exact arXiv IDs and PDF files for the 3 to 5 fixtures, with hashes, page counts, and expected extraction warnings. Do not invent identifiers.
- Exact Gemini model name/version and whether it supports the desired structured output; the OpenRouter fallback model later.
- `all-MiniLM-L6-v2` revision/fingerprint and normalization setting; verify 384 dimensions and CPU loading/embedding time.
- Docker Compose scope: PostgreSQL only, or API plus PostgreSQL. Recommendation: PostgreSQL only for the first local setup, with API/frontend running locally.
- Ingestion and HTTP timeout budgets, the processing deadline, and the stale-processing recovery rule.
- Backup location, retention, restore-test frequency, and whether the PDF data directory is backed up or re-downloadable.
- Evaluation question authorship, manual review capacity, and the development/test split of the 30 questions.
- Whether References are displayed as plain strings or formatted entries.

These are execution choices, not reasons to add infrastructure.

## 6. Assumptions

The core assumes:

- arXiv discovery with explicit user selection; no other sources or uploads.
- Single-user, local/portfolio use; no authentication or multi-tenancy.
- arXiv PDF-only acquisition.
- English, text-focused papers; text, abstract, section structure, and a basic reference list, stored and displayed. No special table/figure/equation handling.
- Local Sentence Transformers embeddings, `all-MiniLM-L6-v2` initially, loaded inside the FastAPI process; an LLM through a provider interface with Gemini initially and OpenRouter as an alternative; free/low-cost preference.
- Single-paper question answering and single-paper search. Multi-paper is later.
- Synchronous ingestion with a loading indicator, measured processing time, and safe timeout/failure handling.
- Semantic-only retrieval, no reranker, basic ID/quote citation validation with page metadata enriched by the system.
- Non-streaming answers and a 30-question evaluation across 3 to 5 papers with manual review.
- Local-first development, simple deployment later, no Kubernetes/object storage.

## 7. Revisit triggers

- Add multi-paper mode when users consistently need evidence across multiple papers and a controlled evaluation shows a gain.
- Add a worker/job queue when ingestion consistently exceeds acceptable request durations or throughput grows.
- Add hosted embeddings if the local model is too slow or too weak for the corpus, while keeping the embedding interface. Benchmark `bge-small-en-v1.5` before considering a hosted provider.
- Add hybrid retrieval when evaluation shows exact-term/identifier failures that pure semantic retrieval cannot fix.
- Add reranking when retrieval recall is adequate but ranking/context precision is poor and latency permits.
- Add advanced citation verification when manual review finds misattributed or unsupported claims that quote matching misses.
- Add table/figure/equation support when users ask about them and extraction quality is sufficient to evaluate.
- Add authentication/multi-tenancy before public deployment or when multiple users/private documents appear.
- Add a dedicated vector database/ANN index when pgvector scale, filtering, or latency measurements justify it.
- Add streaming when perceived latency is a real problem and citation verification can be preserved.
- Add a richer reference-management or citation-graph feature only when basic References storage/display is insufficient.

## 8. Change process

Record decisions with context, options, choice, consequences, and revisit triggers. Update this document before changing a boundary. Keep API and RAG contracts in separate tests. Changing the embedding model, revision, dimension, normalization, chunking policy, prompt, or LLM provider/model requires a version update and an evaluation or reindex plan, not just a code edit.

The architecture is ready for the contract-and-fixture phase. The next step is to record the exact fixture papers, model versions, timeout budgets, and PostgreSQL/backup setup, then build a vertical slice: add and process 3 to 5 papers, search one paper, ask one question with citation validation, and run the 30-question evaluation.
