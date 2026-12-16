# Trail

A research intelligence platform for exploring academic papers.

Trail lets you discover arXiv papers, build a searchable paper library, and ask questions grounded in a paper's content with verifiable citations.

## Features

- **Discover:** Search arXiv by topic, author, or paper ID.
- **Library:** Add papers, track processing status, retry failed ingestion, and delete papers.
- **Private session libraries:** Every new browser session starts with an empty library; papers, documents, chunks, queries, answers and citations are scoped server-side to that session (no account or login).
- **Paper details:** Explore abstracts, extracted sections, metadata, and references.
- **Semantic search:** Find relevant passages with section and page context.
- **Cited Q&A:** Ask questions about a single paper and receive evidence-backed answers with validated citations.
- **RAG evaluation:** Evaluate retrieval quality, answer quality, citation validity, and abstention.

Multi-paper reasoning, hybrid retrieval, reranking, streaming answers, and user accounts are not implemented yet.

## Architecture

Trail uses a modular RAG pipeline with two main flows: document ingestion and question answering.

```mermaid
flowchart LR
    subgraph Ingestion["Document Ingestion"]
        direction TB
        ArxivDiscovery["arXiv Discovery"]
        PDFDownload["PDF Download"]
        TextExtraction["Text Extraction<br/>pdfplumber / pypdf"]
        Preprocessing["Preprocessing<br/>normalization, sections"]
        SectionChunking["Section-aware<br/>Chunking"]
        EmbedModel["Embeddings<br/>all-MiniLM-L6-v2"]

        ArxivDiscovery --> PDFDownload
        PDFDownload --> TextExtraction
        TextExtraction --> Preprocessing
        Preprocessing --> SectionChunking
        SectionChunking --> EmbedModel
    end

    subgraph Storage["Persistent Storage"]
        direction TB
        PGVector["PostgreSQL + pgvector"]
        PaperTable["Papers"]
        ChunksTable["Chunks & Embeddings"]
        QueryTable["Queries & Answers"]
        CitationTable["Citations"]

        PGVector --> PaperTable
        PGVector --> ChunksTable
        PGVector --> QueryTable
        PGVector --> CitationTable
    end

    subgraph QA["Question Answering"]
        direction TB
        QueryInput["Question + Paper ID"]
        QueryEmbed["Query Embedding<br/>MiniLM-L6-v2"]
        SemanticRetrieve["Paper-filtered Retrieval<br/>cosine similarity, Top-K"]
        ContextBuild["Context Building<br/>dedup, token budget"]
        LLMGenerate["LLM Generation<br/>Google Gemini"]
        StructuredAnswer["Structured Answer<br/>claims + quotes"]
        CitationValidate["Citation Validation<br/>schema, chunk IDs"]
        FinalAnswer{"Result"}

        QueryInput --> QueryEmbed
        QueryEmbed --> SemanticRetrieve
        SemanticRetrieve --> ContextBuild
        ContextBuild --> LLMGenerate
        LLMGenerate --> StructuredAnswer
        StructuredAnswer --> CitationValidate
        CitationValidate --> FinalAnswer
    end

    subgraph External["External Services"]
        direction TB
        ArxivAPI["arXiv API"]
        HuggingFace["Hugging Face<br/>Model Weights"]
        GeminiAPI["Google Gemini API"]

        ArxivAPI ~~~ HuggingFace
        HuggingFace ~~~ GeminiAPI
    end

    %% Connect containers rather than internal nodes so TB directions hold.
    Ingestion -->|Writes chunks and embeddings| Storage
    Storage -->|Returns paper-filtered chunks| QA
    QA -->|Persists answers and citations| Storage
    Ingestion -.->|Fetches arXiv data; loads MiniLM weights| External
    QA -.->|Loads MiniLM weights; calls Gemini with context| External

    classDef ingestionBox fill:#1a2e1a,stroke:#4ade80,stroke-width:2px,color:#e0e0e0
    classDef storageBox fill:#0f1f2e,stroke:#38bdf8,stroke-width:2px,color:#e0e0e0
    classDef qaBox fill:#1e1b2e,stroke:#a78bfa,stroke-width:2px,color:#e0e0e0
    classDef externalBox fill:#2e1f0f,stroke:#fdba74,stroke-width:2px,color:#e0e0e0
    classDef resultNode fill:#1a2e1a,stroke:#4ade80,stroke-width:2px,color:#a3e635
    classDef dataStore fill:#042f2e,stroke:#2dd4bf,stroke-width:2px,color:#e0e0e0

    class ArxivDiscovery,PDFDownload,TextExtraction,Preprocessing,SectionChunking,EmbedModel ingestionBox
    class PaperTable,ChunksTable,QueryTable,CitationTable storageBox
    class QueryInput,QueryEmbed,SemanticRetrieve,ContextBuild,LLMGenerate,StructuredAnswer,CitationValidate qaBox
    class ArxivAPI,HuggingFace,GeminiAPI externalBox
    class FinalAnswer resultNode
    class PGVector dataStore
```

**Ingestion:** The selected arXiv PDF is downloaded, extracted, normalized, and split into section-aware chunks. References are stored as metadata rather than retrieval chunks. The chunks are embedded locally using `all-MiniLM-L6-v2` and stored with their metadata and vectors.

**Retrieval and generation:** The question is embedded using the same model. pgvector retrieves the most similar chunks from the selected paper. The context builder deduplicates and formats the passages within a token budget. The configured LLM generates a structured answer containing claims and supporting quotes.

**Citation validation:** Trail checks the answer schema, ensures cited chunk IDs belong to the retrieved results, and verifies quotes against the original chunk text. Unsupported claims are discarded. Answers without sufficient verified evidence are marked accordingly.

The ingestion pipeline runs synchronously within the API process. The RAG services are composed through `RAG_SERVICES_FACTORY`.

## Session libraries, deletion, and cleanup

Trail has no user accounts. On the first API call of a browser session the backend creates an anonymous **research session**, stores only a SHA-256 hash of its token in `research_sessions`, and returns the raw token in a secure, HttpOnly **browser-session cookie** (`trail_session`, no `Max-Age`/`Expires`). The cookie is sent on refresh and navigation, so the library persists within a visit; closing the browser ends the cookie, and the next visit starts with a new, empty library. Session ids/tokens are never returned in API JSON.

Every paper row carries a `session_id` foreign key (unique per `(session_id, source, external_id)`), as do its documents, chunks, queries, answers and citations. Library, ingestion, search, Ask and answer lookups are filtered by the current session server-side, so one session cannot read or reuse another session's copy of a paper — each session ingests its own copy. Public arXiv discovery (`GET /api/v1/discovery/papers`) is session-independent. Cross-session ids return the same `404` as missing resources.

**Delete:** `DELETE /api/v1/library/papers/{paper_id}` (204) deletes the current session's paper and cascades to its document, chunks/embeddings, queries, answers and citations. It returns `404` for another session's paper and `409` while an ingestion for that paper is active/recent. The library UI confirms before deleting and removes the row immediately on success.

**Cleanup:** Sessions inactive for 24 hours (`SESSION_TTL_HOURS`, sliding on `last_seen_at`) are deleted with their data opportunistically — swept on scoped API traffic at most once per `SESSION_CLEANUP_INTERVAL_SECONDS` (default 60s, single-flight per process) and at startup, skipping sessions with an active ingestion — so no extra always-on service is needed. Presenting an expired cookie rotates transparently to a fresh empty library. Public discovery does not create sessions; only library/search/Ask operations do.

**Existing production data:** migration `0004_session_ownership` adds nullable `session_id` columns. Pre-existing rows keep `NULL` and are never matched by the API, so legacy papers stay invisible to every new session rather than being exposed to all of them. To purge them after confirming they are unwanted: `DELETE FROM papers WHERE session_id IS NULL;` (cascades to dependents).

## Production deployment: Cloudflare Pages API proxy

In production the browser never calls the Railway backend directly. It calls the Pages origin itself, and a Pages Function forwards the request server-side:

```text
Browser ── same-origin /api/v1/... ──▶ Cloudflare Pages (https://trail-8hu.pages.dev)
                                          │  functions/api/[[path]].ts (only for /api/*, see below)
                                          └── server-side fetch ──▶ Railway
                                              https://trail-production-a18e2cdd.up.railway.app
```

This makes the backend's `trail_session` cookie a **first-party cookie for the Pages domain**, which fixes production session persistence: previously the frontend called Railway cross-site, so the cookie arrived as a third-party `SameSite=None` cookie that Firefox (and other browsers with third-party-cookie protections) refused to send back, and every request silently started a new empty library. The session middleware, database schema, migration `0004`, paper deletion and the 24-hour cleanup are unchanged — only the transport path changed.

How the pieces fit together:

- **Frontend API client** (`frontend/src/api/httpClient.ts`): production builds use relative URLs (`/api/v1/...` on the Pages origin, `credentials: 'include'` unchanged). Development continues to call the local FastAPI backend directly (`VITE_API_BASE_URL`, default `http://localhost:8000`) — see "Local setup" below. The Railway URL is never a browser-facing build-time dependency; production code ignores any `VITE_API_BASE_URL`.
- **Pages Function proxy** (`frontend/functions/api/[[path]].ts`): forwards the method, path, query string, body and headers (including `Cookie`) to the single fixed backend origin from the server-side `TRAIL_API_ORIGIN` variable. It never accepts an arbitrary upstream URL from the path, query, headers or route params. Responses pass through with their status and body, and each backend `Set-Cookie` is forwarded verbatim as its own header, preserving `HttpOnly`, `Secure`, `SameSite` and `Path`. Every proxied response carries `Cache-Control: no-store` (and `Vary: Cookie`), so session-scoped responses are never cached. A missing/invalid `TRAIL_API_ORIGIN` returns `500 proxy_not_configured`; an unreachable backend returns `502 bad_gateway` as JSON.
- **Routing** (`frontend/public/_routes.json`): only `/api/*` invokes the Function (`{ "version": 1, "include": ["/api/*"], "exclude": [] }`). Static assets and normal React routes are served directly by Pages. Vite copies `public/_routes.json` to `dist/_routes.json` on every build.

### Cloudflare Pages configuration (required)

In the Cloudflare dashboard for the Pages project serving `https://trail-8hu.pages.dev`:

| Setting | Value |
|---|---|
| Root directory | `frontend` |
| Build command | `npm run build` |
| Build output directory | `dist` |
| Production branch | the branch the production deployment already tracks (merge to it, or create a deployment manually) |

**Required runtime environment variable** — Pages project → Settings → Environment variables → **Production** (available at runtime to Functions; not a build-only variable):

```text
TRAIL_API_ORIGIN=https://trail-production-a18e2cdd.up.railway.app
```

Notes:

- This is a **server-side runtime** variable only. Never rename it with a `VITE_` prefix and never expose it in the frontend bundle; the browser only sees same-origin `/api/...` URLs.
- If a production build variable `VITE_API_BASE_URL` pointing at the Railway URL exists from the old cross-site setup, remove it. Production code ignores it, but leaving it invites confusion.
- Use the exact origin above: no trailing path, query or slash. Only its scheme + host are honoured.
- After adding/changing the variable, create a new production deployment so the Function picks it up.
- Railway and Supabase settings are unchanged: the proxy forwards the backend's cookie exactly as issued, and same-origin browser calls need no CORS preflight (the existing credentialed `CORS_ORIGINS` on Railway stays as-is — never `*`).

Verify after deploying:

```bash
curl -i https://trail-8hu.pages.dev/api/v1/health
# → 200 from the backend, via the Pages Function; Cache-Control: no-store

curl -si -c /tmp/trail-cookies.txt https://trail-8hu.pages.dev/api/v1/library/papers | grep -i set-cookie
# → Set-Cookie: trail_session=...; Path=/; HttpOnly; Secure; SameSite=... (no Domain attribute)

curl -si -b /tmp/trail-cookies.txt https://trail-8hu.pages.dev/api/v1/library/papers | grep -i set-cookie
# → no new cookie: the same session is recognised (first-party cookie on the Pages domain)
```

In browser DevTools, production API requests should target `trail-8hu.pages.dev/api/v1/...`, never `*.up.railway.app`.

## Tech stack

| Layer | Technologies |
|---|---|
| Frontend | React 19, TypeScript, Vite, React Router, TanStack Query, Tailwind CSS 4 |
| Backend | Python 3.12, FastAPI, Pydantic, SQLAlchemy, Alembic |
| Ingestion | pdfplumber, pypdf, section-aware chunking |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Retrieval | PostgreSQL, pgvector |
| Generation | Gemini API via httpx |
| Evaluation | Retrieval and RAG evaluation harness |

## Local setup

**Requirements:** Python 3.12, Node.js 22.12+, PostgreSQL 16 with pgvector (or Docker), and a Gemini API key.

### 1. Start PostgreSQL

```bash
docker run -d --name trail-postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=trail \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

### 2. Set up the backend

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env
```

Configure `DATABASE_URL` and `GEMINI_API_KEY` in `.env`. For production also set `ENVIRONMENT=production`, `SESSION_COOKIE_SECURE=true`, `SESSION_COOKIE_SAMESITE=none`, and list the exact Pages origin in `CORS_ORIGINS` (credentialed CORS never allows `*`). See `.env.example`. Production is not actually cross-origin any more: the browser calls the Pages origin and the Pages Function proxy (`TRAIL_API_ORIGIN`, see "Production deployment" above) forwards server-side to Railway, so the session cookie is first-party and third-party-cookie blocking does not apply. The Railway cookie/CORS settings above are kept unchanged and forwarded as-is by the proxy.

### 3. Run migrations and start the API

```bash
alembic -c backend/alembic.ini upgrade head
PYTHONPATH=backend:. uvicorn app.main:app --reload --port 8000
```

Upgrading an existing deployment to session libraries is the same non-destructive migration (`0004_session_ownership`); no database reset is needed. Run `alembic -c backend/alembic.ini current` to verify the revision afterwards.

API documentation: http://localhost:8000/docs

### 4. Start the frontend

In another terminal:

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Local development talks **directly** to the local FastAPI backend — the Pages Function proxy is not involved under Vite: the frontend defaults to `http://localhost:8000` for the API, and `VITE_API_BASE_URL` overrides it. Production builds ignore `VITE_API_BASE_URL` and use relative `/api/v1/...` URLs on the Pages origin instead (see "Production deployment: Cloudflare Pages API proxy" above).

## Tests

```bash
# Frontend
cd frontend
npm test
npm run lint
npm run build

# Backend and RAG (repository root)
python -m pytest backend
python -m pytest rag --ignore=rag/tests/test_real_paper_integration.py
python -m ruff check backend rag
python -m ruff format --check backend rag
```

PostgreSQL integration tests require a disposable database configured through `TRAIL_TEST_DATABASE_URL`. Tests requiring PostgreSQL are skipped when it is unavailable.

## Project scope

Trail currently focuses on single-paper research assistance. Future directions include multi-paper reasoning, hybrid retrieval, reranking, richer document extraction, and advanced citation verification.
