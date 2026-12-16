# Trail

A research intelligence platform for discovering academic papers, searching their contents, and asking questions with verifiable citations.

## Deployment

**Live application:** [Trail](https://trail-8hu.pages.dev)

| Component | Deployment |
|---|---|
| Frontend | Cloudflare Pages |
| API | FastAPI on Railway |
| Database | Supabase PostgreSQL + pgvector |
| Paper files | Railway persistent volume |
| Production API routing | Cloudflare Pages Function proxy |

In production, the frontend sends same-origin `/api/*` requests. A Cloudflare Pages Function forwards them to Railway using the server-side `TRAIL_API_ORIGIN` variable. This keeps the session cookie first-party in the browser.

## Features

- **arXiv discovery:** Search papers and view their metadata and abstracts.
- **Paper library:** Add papers, track ingestion, retry failed processing, and delete papers.
- **Paper details:** View extracted sections, metadata, and references.
- **Semantic search:** Find relevant passages within a selected paper.
- **Single-paper Q&A:** Ask questions and get structured answers with supporting quotes and validated citations.
- **Private sessions:** Each browser session has its own library without an account. Inactive session data is removed after 24 hours.

## Architecture

Trail has two main flows: PDF ingestion and retrieval-augmented question answering.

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

**Ingestion:** A selected arXiv PDF is downloaded, parsed with pdfplumber/pypdf, normalized, and split into section-aware chunks. Sentence Transformers generates `all-MiniLM-L6-v2` embeddings, which are stored with chunk metadata in PostgreSQL/pgvector.

**Question answering:** The question is embedded with the same model. pgvector retrieves relevant chunks from the selected paper; the context builder prepares them for Gemini. The generated answer is structured, then validated against retrieved chunk IDs and source quotes before citations are returned.

## Technology stack

| Layer | Technologies |
|---|---|
| Frontend | React 19, TypeScript, Vite, React Router, TanStack Query, Tailwind CSS 4 |
| API | Python 3.12, FastAPI, Pydantic |
| Database | PostgreSQL, pgvector, SQLAlchemy, Alembic |
| PDF processing | pdfplumber, pypdf |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` |
| RAG | Semantic retrieval, context building, Gemini generation, citation validation |
| Testing and quality | Pytest, Vitest, Oxlint, Ruff |

## Session isolation

Trail has no login or user accounts. The backend issues an HttpOnly browser-session cookie and scopes each library, paper, document, chunk, search, question, answer, and citation to that session. A new browser session starts with an empty library. Sessions inactive for 24 hours are cleaned up, and deleting a paper removes its associated records.

## Local setup

**Requirements:** Python 3.12, Node.js 22.12+, PostgreSQL with the pgvector extension, and a Gemini API key.

1. Create a PostgreSQL database and enable the `vector` extension.
2. From the repository root, create the Python environment and install backend dependencies:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r backend/requirements.txt
   cp .env.example .env
   ```

3. Set `DATABASE_URL` and `GEMINI_API_KEY` in `.env`, then run migrations and start FastAPI:

   ```bash
   alembic -c backend/alembic.ini upgrade head
   PYTHONPATH=backend:. uvicorn app.main:app --reload --port 8000
   ```

4. In another terminal, install and start the frontend:

   ```bash
   cd frontend
   npm install
   cp .env.example .env
   npm run dev
   ```

Local Vite development calls FastAPI directly at `http://localhost:8000`. Set `VITE_API_BASE_URL` in `frontend/.env` to override it. The Cloudflare Pages proxy is used only in production.

API documentation: [localhost:8000/docs](http://localhost:8000/docs).

## Production configuration

- **Cloudflare Pages:** root directory `frontend`, build command `npm run build`, output directory `dist`.
- **Pages runtime variable:** set `TRAIL_API_ORIGIN=https://trail-production-a18e2cdd.up.railway.app` in the Production environment. This is server-side and must not use a `VITE_` prefix.
- **Railway:** configure `DATABASE_URL`, `GEMINI_API_KEY`, `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.5-flash-lite`, and `DATA_DIR`. Keep the persistent volume mounted at the configured data directory.
- **Supabase:** hosts PostgreSQL with pgvector.

Redeploy Pages after changing its runtime variable. Production browser requests should use `https://trail-8hu.pages.dev/api/...`, not the Railway URL directly.

## Tests

Run from the repository root unless noted:

```bash
# Frontend
cd frontend
npm test
npm run lint
npm run build

# Backend and RAG
cd ..
python -m pytest backend
python -m pytest rag --ignore=rag/tests/test_real_paper_integration.py
python -m ruff check backend rag
python -m ruff format --check backend rag
```

PostgreSQL integration tests use a disposable database configured with `TRAIL_TEST_DATABASE_URL`.
