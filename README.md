# Trail

**Trail is a research intelligence platform for discovering academic papers, exploring their contents, and asking questions with evidence-backed answers.**

It brings paper discovery, PDF processing, semantic search, and retrieval-augmented question answering into one workflow.

## Live Demo

[https://trail-8hu.pages.dev](https://trail-8hu.pages.dev)

## What Trail Does

- **Paper discovery:** Search arXiv and explore academic papers through their metadata and abstracts.
- **Personal library:** Add papers, monitor ingestion status, retry failed processing, and manage your collection.
- **PDF understanding:** Extract text, identify document structure, parse sections, and preserve metadata and references.
- **Section-aware chunking:** Split papers into meaningful chunks while retaining their section context.
- **Semantic search:** Find relevant passages using vector embeddings rather than relying only on keyword matching.
- **Research Q&A:** Ask questions about individual papers and receive structured answers grounded in retrieved evidence.
- **Citation validation:** Validate generated claims, source quotes, and chunk references before returning citations.
- **Private sessions:** Use an anonymous browser session with an isolated paper library. No account is required.

## Architecture

Trail has two main workflows: document ingestion and retrieval-augmented question answering.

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

### Document Ingestion

A user discovers and selects a paper. Trail retrieves its PDF, extracts and normalizes its text, identifies document sections, and creates section-aware chunks.

Sentence Transformers generates embeddings for those chunks, which are stored alongside their metadata in PostgreSQL with pgvector.

Ingestion uses a persistent job queue with retries, leases, and recovery mechanisms.

### Retrieval and Question Answering

When a user asks a question, Trail embeds the query and retrieves relevant chunks from the selected paper using vector similarity.

The retrieved evidence is assembled into a bounded context and passed to Google Gemini. The generated response is structured into claims and supporting quotes.

Trail's citation validation layer checks generated claims against retrieved chunk IDs and source quotes before returning the answer.

## Screenshots

### Paper Discovery

![Paper Discovery](docs/screenshots/discovery.png)

### Paper Library

![Paper Library](docs/screenshots/library.png)

### Semantic Search

![Semantic Search](docs/screenshots/search.png)

### Research Q&A

![Research Q&A](docs/screenshots/ask.png)

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite, React Router, TanStack Query, Tailwind CSS |
| Backend | Python 3.12, FastAPI, Pydantic |
| Database | PostgreSQL, pgvector, SQLAlchemy, Alembic |
| PDF Processing | pdfplumber, pypdf |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Generation | Google Gemini API |
| Testing | Pytest, Vitest, Oxlint, Ruff |

## Local Setup

Trail is designed to run locally with its complete application workflow: frontend, API, database, PDF ingestion, embeddings, semantic retrieval, and question answering.

### Prerequisites

- Python 3.12
- Node.js 22.12 or newer
- PostgreSQL with the pgvector extension
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/wesu-11/Trail.git
cd Trail
```

### 2. Set Up PostgreSQL

Create a database:

```bash
createdb trail
```

Enable pgvector in the `trail` database:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

The extension must be installed and available on your PostgreSQL server. Run the SQL as a database administrator if your application user does not have permission to create extensions.

### 3. Set Up the Backend

Create a Python virtual environment:

```bash
python3.12 -m venv .venv
```

Activate it:

```bash
# Bash / Zsh
source .venv/bin/activate

# Fish
source .venv/bin/activate.fish
```

Install backend dependencies:

```bash
python -m pip install -r backend/requirements.txt
```

Copy the environment template:

```bash
cp .env.example .env
```

Configure the root `.env` file:

```env
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/trail

GEMINI_API_KEY=your_gemini_api_key
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite

ENVIRONMENT=development
CORS_ORIGINS=http://localhost:5173

DATA_DIR=./data
```

Replace the database credentials and Gemini API key with your own values. Never commit your `.env` file.

### 4. Run Database Migrations

From the repository root:

```bash
alembic -c backend/alembic.ini upgrade head
```

This initializes the local database using the project's migration history.

### 5. Start the Backend

```bash
PYTHONPATH=backend:. uvicorn app.main:app --reload --port 8000
```

For Fish shell, use:

```fish
env PYTHONPATH="backend:." uvicorn app.main:app --reload --port 8000
```

The backend will be available at:

- API: http://localhost:8000
- Interactive API documentation: http://localhost:8000/docs
- Health: http://localhost:8000/api/v1/health

### 6. Set Up and Start the Frontend

Open another terminal:

```bash
cd frontend
npm ci
cp .env.example .env
npm run dev
```

The frontend will be available at:

http://localhost:5173

During local development, Vite communicates directly with FastAPI at `http://localhost:8000`. The backend URL can be changed using `VITE_API_BASE_URL` in `frontend/.env`.

### Local Development Notes

- The first embedding operation downloads the Sentence Transformers model weights. An internet connection is required.
- Paper files and cached model weights are stored under `DATA_DIR`.
- PostgreSQL and pgvector must be running before starting the backend.
- Each new browser session starts with its own empty library.
- Session data is cleaned up after 24 hours of inactivity.
- A Gemini API key is required for question generation.

## Running Tests

Run commands from the repository root unless noted.

**Frontend**

```bash
cd frontend
npm test
npm run lint
npm run typecheck
npm run build
```

**Backend**

```bash
cd ..
python -m pytest backend
```

**RAG**

```bash
cd rag
python -m pytest --ignore=tests/test_real_paper_integration.py
cd ..
```

**Code Quality**

```bash
python -m ruff check backend rag
python -m ruff format --check backend rag
```

PostgreSQL integration tests use a disposable database configured through `TRAIL_TEST_DATABASE_URL`.

## Deployment

The hosted application uses:

| Component | Service |
|---|---|
| Frontend | Cloudflare Pages |
| Backend API | Railway |
| Database | Supabase PostgreSQL + pgvector |
| Persistent paper storage | Railway Volume |

The production frontend communicates with the Railway API through a Cloudflare Pages Function proxy.

---

**Trail — from paper discovery to evidence-backed research.**
