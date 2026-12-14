# Trail

Trail is a research assistant for arXiv papers: discover papers, process them into a local library, search within them semantically, and ask questions that are answered only from the paper's own passages with mechanically verified citations.

## Features

- **Discover** arXiv papers by topic, author, or id.
- **Library** of processed papers with status, chunk/reference counts, and retry for failures.
- **Paper details**: abstract, document metadata, extraction warnings, and references.
- **In-paper semantic search** with section and page metadata.
- **Cited Q&A**: single-paper answers where every claim is tied to a quote validated against the retrieved text.

Multi-paper reasoning, hybrid search/reranking, streaming answers, and user accounts are not implemented yet.

## Tech stack

- **Frontend:** React 19, TypeScript, Vite, React Router, TanStack Query, Tailwind CSS 4. Tested with Vitest + Testing Library; linted with oxlint.
- **Backend:** Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2, Alembic, uvicorn.
- **RAG:** `sentence-transformers` `all-MiniLM-L6-v2` (384-d, CPU), pdfplumber/pypdf, Google Gemini via its REST API (`httpx`).
- **Data:** PostgreSQL 16 + pgvector. The test suite can run on SQLite through SQLAlchemy.

## Architecture

```mermaid
flowchart TB
  subgraph FE["Frontend · React 19 + TypeScript + Vite"]
    UI["Pages: Discover · Library · Paper detail<br/>Panels: Overview · References · Search · Ask"]
    APIINT["TrailApi interface<br/>createHttpClient()"]
    UI -- "discover · select · add · search · ask" --> APIINT
  end

  subgraph BACK["FastAPI backend · backend/app"]
    ROUTES["Routers · /api/v1<br/>health · discovery · library · search · ask · answers"]
    DSVC["DiscoveryService"]
    LSVC["LibraryService"]
    SSVC["SearchService"]
    QASVC["QAService"]
    ROUTES --> DSVC
    ROUTES --> LSVC
    ROUTES --> SSVC
    ROUTES --> QASVC
  end

  subgraph RAG["RAG pipeline · rag/"]
    ING["TrailIngestionPipeline.process()<br/>isolated worker process"]
    PDF["PdfExtractor<br/>pdfplumber → pypdf fallback"]
    STRUCT["preprocess + build_structured_document<br/>normalization · sections · references"]
    CHUNK["SectionAwareChunker"]
    EMB["MiniLMEmbedder<br/>all-MiniLM-L6-v2 · 384-d · CPU"]
    RET["PgVectorRetriever"]
    CTX["TrailContextBuilder"]
    GEN["GeminiLLMProvider"]
    VAL["TrailCitationValidator"]
  end

  subgraph EXT["External services"]
    ARXIV["arXiv API<br/>export.arxiv.org"]
    PDFS["arXiv PDF downloads"]
    GEMINI["Google Gemini API"]
    HF["Hugging Face<br/>MiniLM weights"]
  end

  subgraph DB["PostgreSQL 16 + pgvector"]
    PAPERS[("papers")]
    DOCS[("documents")]
    CHUNKS[("chunks<br/>384-d embeddings")]
    QUERIES[("queries")]
    ANSWERS[("answers")]
    CITES[("citations")]
  end

  APIINT -- "HTTP JSON" --> ROUTES

  DSVC -- "search" --> ARXIV
  LSVC -- "metadata + PDF URL" --> ARXIV
  LSVC --> ING
  ING -- "download" --> PDFS
  ING --> PDF --> STRUCT --> CHUNK --> EMB
  EMB -. "loads model" .-> HF

  LSVC -- "persists" --> PAPERS
  LSVC -- "persists" --> DOCS
  LSVC -- "persists" --> CHUNKS

  SSVC --> RET
  QASVC --> RET
  RET --> EMB
  RET -- "cosine top-k" --> CHUNKS

  QASVC --> CTX --> GEN --> GEMINI
  QASVC --> VAL
  QASVC -- "persists" --> QUERIES
  QASVC -- "persists" --> ANSWERS
  QASVC -- "persists" --> CITES
  CITES --> CHUNKS
```

Solid arrows are implemented data flow; the dashed arrow is the one-time model download. Ingestion is synchronous from the API's point of view: `POST /api/v1/library/papers` returns when the PDF has been processed, and the pipeline runs in a separate, deadline-bounded worker process.

## Prerequisites

- Python 3.12
- Node.js 22.12+ (CI uses Node 22)
- PostgreSQL 16 with pgvector, or Docker to run it
- A Gemini API key for answer generation
- Network access to arXiv (discovery and PDFs) and Hugging Face (first embedding-model download)

## Configuration

Backend settings come from a root `.env` (gitignored; see `.env.example`) or the environment. The frontend has its own `frontend/.env`.

| Variable | Where | Purpose |
|---|---|---|
| `DATABASE_URL` | backend | PostgreSQL URL, e.g. `postgresql+psycopg://postgres:postgres@localhost:5432/trail`. Required outside tests. |
| `GEMINI_API_KEY` | backend | Gemini API key used by the answer generator. Read from the process environment. |
| `LLM_PROVIDER` | backend | `gemini` (default) or `mock` for offline development. |
| `LLM_MODEL` | backend | Gemini model id; defaults to `gemini-3.5-flash-lite`. |
| `CORS_ORIGINS` | backend | JSON list of allowed origins; defaults to `["http://localhost:5173"]`. |
| `DATA_DIR` | backend | Directory for downloaded PDFs; defaults to `./data`. |
| `VITE_API_BASE_URL` | frontend | Backend origin; defaults to `http://localhost:8000`. |

Never put API keys in `VITE_*` variables: Vite inlines them into the browser bundle.

## Local setup

Run backend commands from the repository root so the root `.env` is found.

```bash
# 0. Create the Python environment (once)
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

1. **PostgreSQL + pgvector**

   ```bash
   docker run -d --name trail-postgres \
     -e POSTGRES_USER=postgres \
     -e POSTGRES_PASSWORD=postgres \
     -e POSTGRES_DB=trail \
     -p 5432:5432 \
     pgvector/pgvector:pg16
   ```

   (Restart later with `docker start trail-postgres`. The migration enables the `vector` extension.)

2. **Backend configuration and migrations**

   ```bash
   cp .env.example .env
   # Edit .env:
   #   DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/trail
   #   GEMINI_API_KEY=<your key>
   #   (optional) LLM_PROVIDER, LLM_MODEL, CORS_ORIGINS, DATA_DIR

   export DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/trail
   (cd backend && alembic upgrade head)
   ```

3. **Backend**

   ```bash
   PYTHONPATH=backend:. uvicorn app.main:app --reload --port 8000 --env-file .env
   ```

   `--env-file` loads the root `.env` into the process environment (the Gemini key is read from there). Alternatively, `export GEMINI_API_KEY=...` in the shell.

   The API is at `http://localhost:8000` (`/docs` for OpenAPI).

4. **Frontend** (another terminal)

   ```bash
   cd frontend
   npm install
   cp .env.example .env   # optional: VITE_API_BASE_URL=http://localhost:8000 is the default
   npm run dev            # http://localhost:5173
   ```

## Tests

```bash
# Frontend
cd frontend
npm test
npm run lint
npm run build

# Backend
cd backend
python -m pytest

# RAG
cd rag
python -m pytest --ignore=tests/test_real_paper_integration.py

# Python lint/format (repo root)
python -m ruff check backend rag
python -m ruff format --check backend rag
```

PostgreSQL-specific backend and RAG tests are skipped unless `TRAIL_TEST_DATABASE_URL` points at a disposable database. Run the command from `backend/` or `rag/` as needed:

```bash
docker exec trail-postgres createdb -U postgres trail_test
TRAIL_TEST_DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/trail_test python -m pytest
```
