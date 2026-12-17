# Trail System Design (Frozen Single-Paper Baseline)

Status: contract-and-fixture baseline for implementation. This document describes the approved first version: arXiv discovery, explicit paper selection, synchronous PDF processing, local all-MiniLM-L6-v2 embeddings, Gemini-first LLM access through a provider interface, single-paper search and question answering with citations, and a small evaluation set. Multi-paper behavior, tables/figures/equations, workers, and separate vector infrastructure are out of scope for now.

## 1. Purpose and final scope

Trail is a local, single-user research assistant. A user searches arXiv, selects a paper, adds it to a personal library, reads basic references, searches within that paper, and asks a question about it. Answers are grounded in retrieved passages and linked back to the paper, section, page, and quoted evidence.

The first version is a narrow vertical slice: discovery, selection, synchronous ingestion, text extraction, chunking, local embedding, retrieval, generation through a provider interface, citation validation, and a small evaluation. It is not a multi-paper research engine, a multi-user platform, or a general document parser.

### Approved decisions

1. Embeddings: `all-MiniLM-L6-v2` is the initial model. `bge-small-en-v1.5` is an alternative to benchmark later.
2. LLM: Gemini is the initial provider. OpenRouter is an alternative. The provider interface remains interchangeable.
3. Embedding execution: the embedding model loads inside the FastAPI process.
4. References: extracted references are stored and displayed in a basic References section.
5. Initial corpus: 3 to 5 research papers.
6. Database: local PostgreSQL with pgvector, preferably through Docker.
7. Backups: simple manual database backups.
8. Ingestion: synchronous processing with a loading indicator. Measure actual processing time and handle timeouts and failures safely.

### Core use cases

1. Search arXiv by topic and inspect metadata.
2. Select a paper and add it to the library.
3. Process the PDF synchronously into text, sections, chunks, and embeddings.
4. View basic references.
5. Search within one paper.
6. Ask one question about one paper and receive a cited answer.
7. Run a small evaluation over the 3 to 5 paper corpus.

### Deliberately out of scope for the first version

- Microservices, Kubernetes, a worker process, job tables, brokers, or background processing.
- A separate vector database or object storage.
- Multi-paper retrieval, multi-paper synthesis, multi-hop reasoning, and connection discovery.
- Structured table QA, figure QA, equation-aware retrieval, and citation-graph analysis.
- HTML or LaTeX acquisition/parsing. arXiv PDF is the source.
- Authentication, multi-user libraries, shared workspaces, and public deployment hardening.
- Streaming responses, chat history, fine-tuning, and domain-specific embedding training.
- Hybrid search, reranking, advanced citation verification, and API-based embeddings unless a measured need appears.
- A general web crawler or arbitrary website ingestion.

### Final operating assumptions

- Single user, local/portfolio use; no login or tenant isolation.
- English academic papers; text, abstract, section structure, and a basic reference list. No special table/figure/equation handling.
- Local PostgreSQL with pgvector, preferably Docker for PostgreSQL only. The API and frontend can run locally during development.
- Manual `pg_dump` backups, with a restore check.
- 3 to 5 papers for the initial corpus and evaluation.
- Synchronous ingestion in the API request, with a loading indicator, measured processing time, and safe failure/retry behavior.
- No streaming. The user waits for a response and sees progress/loading state.

## 2. System overview

Trail is a modular monolith with one web API process. The frontend is a separate client. The API handles discovery, library additions, synchronous ingestion, single-paper search, single-paper question answering, and persistence.

The RAG pipeline is a Python library inside the backend with explicit interfaces for parsing, chunking, embeddings, retrieval, generation, and citation validation. The backend orchestrates it. The frontend never calls models directly.

The embedding model loads inside the FastAPI process using Sentence Transformers. The LLM is reached through a provider adapter; Gemini is the initial provider, with OpenRouter as an alternative. PostgreSQL runs locally, preferably in Docker, with the pgvector extension. Original PDFs are stored in a local data directory. Manual database backups use `pg_dump`.

### Component overview

```text
+----------------------+      HTTPS/JSON      +----------------------+
| Browser: React/TS    |<-------------------->| FastAPI API          |
| discovery, library,  |                     | validation, use      |
| references, search,  |                     | cases, responses     |
| ask, citations       |                     +----+--------+----------+
+----------+-----------+                          |          |
           |                                      v          v
           |                        +----------------------+  +------------------+
           |                        | PostgreSQL           |  | Local embedding  |
           |                        | papers, chunks,      |  | all-MiniLM-L6-v2 |
           |                        | vectors, answers     |  | in API process   |
           |                        +----------------------+  +------------------+
           |                                                       |
           |                                        +--------------v---------------+
           |                                        | LLM provider adapter       |
           |                                        | Gemini initially,          |
           |                                        | OpenRouter alternative     |
           |                                        +----------------------------+
           |
           +--------> arXiv (discovery metadata and PDF source)

Manual pg_dump backup -> local backup file
Evaluation CLI -> same RAG interfaces -> reports
```

The important boundaries: the frontend never calls an embedding or LLM model directly; the RAG modules do not import HTTP request objects; provider-specific types stay inside adapter code.

### Runtime components

- API process: discovery, library, synchronous ingestion, search, question answering, persistence, and local model loading.
- Frontend: discovery, library, references, single-paper search, question asking, citations, loading/error states.
- PostgreSQL: papers, documents, chunks, vectors, queries, answers, citations.
- Local embedding model: Sentence Transformers, loaded in the API process.
- LLM provider: Gemini initially, OpenRouter as an alternative, through an adapter.
- arXiv: discovery metadata and PDF sources.
- Backup: manual `pg_dump` of PostgreSQL, with the PDF data directory noted separately.
- Evaluation CLI: offline runs over the small question set.

There is no worker, queue, or broker. One API process is enough for 3 to 5 papers and one user.

## 3. Component responsibilities

Each entry covers purpose, input, output, caller, data, and connections.

### 3.1 Frontend

What it does: provides arXiv search, add-to-library, library list, a basic References section, single-paper search, single-paper question asking, citation display, loading indicators, and error states.

Why it exists: the user needs a simple path from discovery to a grounded answer without writing API requests.

Input: search query, selected paper, question, UI state.

Output: API requests and displayed results, references, citations, and errors.

Called by: the user through the browser.

Data: no direct database access. It keeps transient UI state only.

Connections: calls `/api/v1`. It renders references and citations using system-returned metadata. It does not call embeddings or the LLM.

Core behavior: discovery, add, library list, references, single-paper search, single-paper ask, retry a failed addition, and loading/timeout/error states. No streaming, chat history, or multi-paper mode.

### 3.2 API layer

What it does: exposes versioned HTTP endpoints, validates requests, calls application services, and returns JSON or consistent errors.

Why it exists: it separates the external contract from internal logic and gives the frontend a stable surface.

Input: HTTP path/query parameters and JSON bodies.

Output: JSON responses with appropriate status codes.

Called by: the frontend.

Data: reads and writes through application services. It contains no RAG logic.

Connections: calls use cases such as discover, add paper, list library, get paper/references, search paper, ask paper, and get answer. It serves health checks and generated OpenAPI documentation.

Core behavior: `/api/v1` routes, JSON, no authentication, limit/offset pagination, idempotent adding by arXiv ID, synchronous processing, and clear error codes. The add endpoint waits for processing and returns the final status. OpenAPI is generated from models.

### 3.3 Application services

What it does: implements use cases and coordinates components. Examples: search arXiv, add and process a paper, list the library, get references, search one paper, ask one paper, retrieve a stored answer.

Why it exists: the API should not know about chunking, prompts, or provider details. Services keep use cases together and can be reused by the evaluation CLI.

Input: validated inputs such as an arXiv ID, a paper UUID, a query, and a question.

Output: use-case results such as a paper record with status, search results, or a validated answer with citations.

Called by: the API and the evaluation CLI.

Data: papers, documents, chunks, queries, answers, and citations through data-access code.

Connections: calls discovery, ingestion/processing, embedding, retrieval, context building, generation, and validation. It owns write transactions and cleanup. It logs processing time and enough context to debug failures.

Core behavior: resolve the paper, check readiness, process synchronously for additions, retrieve only from the selected paper, persist answers and citations, and return clear failure states. Add operations are idempotent by arXiv ID.

### 3.4 Ingestion and processing pipeline

What it does: downloads the arXiv PDF, stores it, extracts text and structure, preprocesses it, extracts metadata and references, chunks it, embeds chunks with the local model, and writes everything to PostgreSQL.

Why it exists: this turns a PDF into reliable retrieval units. It is the most error-prone part of the system, so it needs clear inputs, outputs, timing, and failure states.

Input: paper metadata and an arXiv PDF URL, obtained after the user selects a paper.

Output: a ready paper with a document, references, text blocks, sections, chunks, and vectors; or a failed paper with a specific error and processing time.

Called by: the application service when a paper is added or reprocessed.

Data: original PDF in the local data directory; paper, document, chunk, and vector rows in PostgreSQL. Extraction and chunking work in memory before the final write.

Connections: uses the PDF parser, preprocessing, chunker, embedding provider, and database. It runs inside the API request, not a worker.

Core behavior:
- Use the arXiv PDF as the source. Store the original file and a SHA-256 content hash.
- Extract text, abstract, headings, section structure, and a basic reference list. Do not build special table, figure, or equation handling.
- Separate headers, footers, and the reference list from answer text. Store references and display them in a basic References section.
- Chunk section-aware text with a 512-token maximum and about 10 percent overlap. Keep the abstract as its own chunk or chunks. Exclude references from retrieval.
- Embed every chunk with `all-MiniLM-L6-v2` inside the API process. Use cosine similarity.
- Write paper, document, chunks, and vectors in a transaction where practical. Mark the paper ready only when its chunks are complete.
- Measure and record processing time. Enforce an ingestion deadline. On timeout or failure, mark the paper/document failed with a specific error, clean up partial work, and do not mark it ready.
- Retrying an addition should reprocess a failed paper and avoid duplicating chunks.

Failure cases: missing PDF, rate limits, timeouts, encrypted or scanned PDFs, broken links, very little extracted text, embedding failure, and processing deadline exceeded. Transient errors get a small number of retries. Permanent failures are visible with a specific message. A retry after a failed addition reprocesses the paper. A concurrent add while processing returns a clear conflict/processing state.

### 3.5 Embedding provider and execution

What it does: converts chunk text and question text into vectors using the local `all-MiniLM-L6-v2` Sentence Transformers model.

Why it exists: retrieval needs a consistent vector space. Local embeddings avoid per-token embedding costs and fit the free/low-cost preference.

Input: chunk texts for indexing and a question for retrieval.

Output: vectors, plus model name, revision/fingerprint, dimension, and normalization behavior.

Called by: the ingestion pipeline for chunks and the retrieval service for questions.

Data: vectors are written with chunks. There is no separate vector database.

Connections: the embedding provider is an internal interface. The default implementation loads `all-MiniLM-L6-v2` inside the FastAPI process. The core does not depend on a specific model class.

Core behavior:
- Use `all-MiniLM-L6-v2` as the initial model. It is commonly 384-dimensional; verify the model card and use 384 in the schema.
- Load the model once when the API process starts and reuse it. The first run may download model files; cache them locally.
- Define document and query input conventions from the model card. If the model does not require different prefixes, use plain text consistently. Record the exact embedding input policy.
- Use cosine similarity. Record whether vectors are normalized and keep that consistent. If the model is used with normalized embeddings, store `embedding_normalized = true`.
- Store `embedding_model`, `embedding_revision`/fingerprint, `embedding_dim`, `embedding_normalized`, `index_version`, and `chunking_version` on each chunk. Store the current index version on the paper.
- Fail ingestion if any chunk cannot be embedded; do not mark the paper ready with a partial index.
- Re-embedding is required when the model, revision, dimension, normalization/pooling, tokenizer, chunking policy, text normalization, or embedding input context changes. See section 10.

Later: `bge-small-en-v1.5` can be benchmarked behind the same interface. It is not the initial model.

### 3.6 PostgreSQL and pgvector

What it does: stores papers, documents, chunks, vectors, queries, answers, citations, and references. It provides transactions, uniqueness, foreign keys, and similarity search.

Why it exists: the project needs structured relationships and vector search in one place, with a single source of truth and a small operational footprint.

Input: inserts, updates, selects, and cosine-similarity queries.

Output: rows and scored chunks.

Called by: application services and retrieval.

Data: all core data. PDFs live in the local data directory; PostgreSQL stores paths and metadata.

Connections: the API and retrieval use the same database. pgvector provides cosine similarity.

Core behavior:
- Local PostgreSQL with pgvector, preferably Docker for PostgreSQL. The API and frontend can run locally during development.
- Use a 384-dimensional vector column for `all-MiniLM-L6-v2`.
- Use exact vector search initially. Add HNSW later only if measurements require it.
- Use foreign keys and unique constraints: one paper per source/external ID, one active PDF per paper, unique chunks per document, and valid answer/citation links.
- Use migrations. Use transactions around ingestion so a failed paper does not leave a half-indexed ready state.
- Keep chunk text for quote verification. Deleting chunks must remove or invalidate their vectors.
- Store basic references in a JSONB field on the document; the API/frontend displays them. References are not chunks.

Later: a dedicated vector database, ANN indexes, or multi-paper scope tables if requirements change.

### 3.7 Retrieval

What it does: embeds the question and searches for the most similar chunks from one paper.

Why it exists: retrieval determines which evidence the language model can use.

Input: a question and one paper UUID.

Output: an ordered list of scored chunks from that paper, with metadata.

Called by: the single-paper question-answering service.

Data: reads chunk text, embeddings, and paper metadata from PostgreSQL.

Connections: uses the same local embedding model as ingestion. It queries pgvector with cosine similarity and filters by the paper ID and current index version.

Core behavior:
- Retrieve a small candidate set, for example 8 to 12 chunks, from the selected paper and current index version.
- Do not use a hard similarity threshold initially; a threshold can cause unnecessary abstention.
- If the paper has no chunks or no results, return an empty list and let the answer service produce an insufficient-evidence response.
- Log the question, paper ID, candidate IDs, scores, and model/index versions for evaluation.
- Internally, the retrieval function can accept a list of paper IDs even though the first API passes one. This is the seam for later multi-paper support.

Later: hybrid retrieval, reranking, query expansion, and multi-paper filtering.

### 3.8 Context builder

What it does: turns retrieved chunks into a bounded, labeled context for the LLM.

Why it exists: models have finite context, and clear source labels are needed for citations.

Input: retrieved chunks from one paper, the question, and a token budget.

Output: a formatted context string and metadata about included chunks and estimated tokens.

Called by: the question-answering service before generation.

Data: reads chunk metadata; does not change the database.

Connections: sits between retrieval and generation, and passes the same chunks to citation validation.

Core behavior:
- Deduplicate overlapping chunks.
- Cap total chunks, for example 8, and fit a token budget of roughly 4,000 to 6,000 tokens including instructions.
- Include a source header: paper title, authors/year/venue when available, section path, and chunk ID. Page numbers may be included for context, but the LLM output schema must not accept page fields; the system enriches final citations with page numbers from chunk metadata.
- Preserve exact chunk text for quote verification. Do not paraphrase context.
- Exclude references and boilerplate.
- If there are no usable chunks, return an empty context and an insufficient-evidence result.

Later: per-paper caps and multi-paper context ordering.

### 3.9 LLM provider and generation

What it does: generates a structured answer with claims and citations through a provider-independent interface. Gemini is the initial provider; OpenRouter is an alternative.

Why it exists: the LLM synthesizes retrieved evidence into a readable response. The interface lets the project change providers without changing the RAG core.

Input: the assembled context, the question, and a response schema.

Output: a structured object with an answer, claims, cited chunk IDs, quotes, and an insufficient-evidence flag.

Called by: the question-answering service.

Data: no direct database writes. The provider name, model, and prompt version are recorded by the service.

Connections: the generation service depends on an `LLMProvider` interface. A Gemini adapter implements it; an OpenRouter adapter can follow later. The core builds the prompt and validates the JSON.

Core behavior:
- Use structured output when available. If the provider cannot enforce a schema, prompt for JSON, parse it, and validate strictly.
- Instruct the model to answer only from the context, cite every substantive claim, avoid outside facts, and say when evidence is insufficient.
- Use low temperature, for example 0 to 0.2.
- Pin the provider, model, and prompt version.
- Do not let the model invent chunk IDs, URLs, page numbers, titles, or paper metadata. Citations must use retrieved chunk IDs. The system resolves paper/section/page from the chunk.
- Make at most one retry for transient provider failures, then return a safe error. Do not return a fabricated answer.
- Treat retrieved text as untrusted data: papers may contain instructions aimed at the model. The prompt says document text is evidence, not commands. This reduces but does not eliminate prompt-injection risk.
- No streaming in the first version.

Later: OpenRouter adapter, streaming, multi-step retrieval, and additional providers.

### 3.10 Citation validation

What it does: checks the generated answer and citations against the exact retrieved chunks. It verifies that cited chunk IDs belong to the retrieved set and that quotes appear in those chunks. It enforces a strict output schema so the model cannot invent page numbers, URLs, titles, or chunk IDs.

Why it exists: a language model can produce fluent text with fabricated or mismatched citations. Mechanical checks are deterministic and catch common failures.

Input: structured model output and the exact retrieved chunks.

Output: a validated answer, citations with support status, a verification status, and a record of dropped claims.

Called by: the question-answering service after generation.

Data: reads retrieved chunk text; stores validation results with the answer.

Connections: between generation and persistence/response. It does not call the LLM again in the first version.

Core behavior: see section 9 for the full rule set. In brief: strict schema, one citation per claim, chunk IDs must be retrieved, quotes must be exact normalized substrings, unsupported claims are dropped, and no answer is returned if no claim is verified.

Limitation: quote matching catches fabricated IDs and quotes, not misattribution where a real quote supports a different claim. Entailment, claim coverage and contradiction detection are later; repair is bounded to one revalidated attempt.

### 3.11 Evaluation harness

What it does: runs retrieval and question answering over a small single-paper question set for the 3 to 5 paper corpus, calculates metrics, and writes reports.

Why it exists: without measurement, improvements are opinions.

Input: a versioned question set with gold chunks and answer expectations, the configured system, and run parameters.

Output: per-question and aggregate metrics, retrieved chunks, answers, citations, and a JSON/CSV report.

Called by: a command-line script or developer, not the normal request path.

Data: reads the question set and system data; writes reports. Evaluation data can live in version-controlled JSONL files rather than database tables.

Connections: uses the same retrieval and generation interfaces as the application. Records provider/model, prompt, index, and chunking versions.

Core behavior: 30 questions across 3 to 5 papers, mostly answerable plus unanswerable/limitation cases. Include abstract, methods/results, multi-sentence, exact-term, and cross-section questions. Measure retrieval recall, citation validity, answer correctness by manual review, abstention, latency, and processing time. Keep a development subset and a frozen test subset. Do not tune on the test subset.

Later: larger sets, multi-paper questions, calibrated LLM judges, nDCG/MRR, and CI regression gates.

## 4. Data flows

### 4.1 Discovery, selection, and synchronous ingestion

1. The user searches arXiv in the frontend.
2. The frontend calls `GET /api/v1/discovery/papers?q=...&limit=...&offset=...`.
3. The API validates the query and calls the discovery service.
4. The service queries the arXiv API with rate-limit and retry handling. It normalizes title, authors, abstract, publication date, arXiv ID, categories, and PDF URL.
5. The API returns results with the external arXiv ID and metadata. It does not create a library paper yet.
6. The user selects a paper and chooses add to library.
7. The frontend calls `POST /api/v1/library/papers` with the external arXiv ID.
8. The API validates the ID, finds or creates a paper record with an internal UUID, and sets it to processing.
9. The application service downloads the arXiv PDF, stores it in the local data directory, and computes a SHA-256 content hash.
10. Extraction reads the PDF and produces text blocks, abstract, section headings, page/character offsets, and a basic reference list.
11. Preprocessing cleans text, builds the section tree, and separates the reference list from answer text.
12. Chunking creates section-aware chunks with deterministic IDs, section metadata, page/character spans, and quality flags. References are stored as document metadata and are not chunks.
13. Embedding generates vectors for every chunk with `all-MiniLM-L6-v2` inside the API process.
14. The service writes the paper, document, chunks, and vectors in a transaction, then sets the paper ready. On failure or deadline, it sets the paper/document failed with an error, cleans up partial work, and does not mark it ready.
15. The API returns the internal paper UUID, status, document/chunk/references counts, processing time, or an error. The frontend shows a loading indicator during processing and a ready/failed state afterward.
16. The paper can now be searched and questioned.

Idempotency and duplicate additions:
- Adding an already ready paper returns 200 with current state and does not reprocess or duplicate chunks.
- Adding a failed paper reprocesses it. The old document/chunks are replaced transactionally or cleaned up, so failed partial work does not remain.
- Adding a paper while it is processing returns a clear 409 `paper_processing` response with the current status, or the API may wait briefly for the first request. Choose one behavior and document it. The recommended behavior is to return 409 quickly; the client can retry.
- Concurrent requests are protected by a database row lock or a unique active-processing constraint. Do not start two ingests for the same paper.

Timeouts and cleanup:
- Configure an ingestion deadline (for example 120 seconds, adjustable) and a shorter arXiv/HTTP timeout.
- If ingestion exceeds the deadline, mark the paper failed with `ingestion_timeout`, clean up partial document/chunk rows, and return a failure response. Do not leave a paper ready with partial chunks.
- If the process crashes while processing, the paper may remain in `processing`. Use a processing timestamp/lease so a retry after a defined stale period can take over. Document the recovery rule.
- Use a database transaction for the final write. Embedding happens before the final insert where practical, so a failure before the write leaves no partial chunks. If rows are written incrementally, clean them up on failure.
- The frontend should show elapsed processing time and a retry action. The API response should include `processing_time_ms` when available.

Failure cases: arXiv unavailable, rate limits, missing PDF, scanned/encrypted PDF, poor extraction, embedding failure, duplicate addition, and timeout. Transient errors get a few retries. Permanent failures are visible with a specific message.

### 4.2 Single-paper question answering

1. The user selects a ready paper and enters a question.
2. The frontend calls `POST /api/v1/ask` with the paper UUID and question.
3. The API validates the request and checks that the paper is ready and on the current index version.
4. The answer service embeds the question with the same `all-MiniLM-L6-v2` model used for chunks.
5. Retrieval queries pgvector for the most similar chunks from that paper and current index version, returning a small candidate set such as 8 to 12.
6. If there are no chunks or no results, the service returns insufficient evidence and logs the query.
7. The context builder selects, deduplicates, caps, and formats the chunks with paper title, section path, and chunk ID. It respects a token budget.
8. Generation calls the Gemini provider (or the configured provider) with the question and context, requesting a strict structured answer: answer, claims with one chunk ID and exact quote each, and an insufficient-evidence flag.
9. If the provider fails after a limited retry, the service returns a safe error or unavailable response. It does not return an unverified answer.
10. Citation validation enforces the schema, checks that every cited chunk ID is in the retrieved set, and checks that every quote is an exact normalized substring of that chunk. Unsupported claims are dropped. If all claims are verified, the answer is verified. If some are verified, the response is partial with a safe message and verified evidence. If none are verified, it is insufficient evidence.
11. The service persists the query, paper ID, retrieved chunk IDs, answer, validated claims, provider/model, prompt version, embedding/index/chunking versions, verification status, and citations with quotes and support status.
12. The API returns the answer, citations, paper/section/page metadata, verification status, warnings, and timing. The frontend shows the answer and an evidence panel with the quoted passage, section, page, and paper link. It also shows the paper's basic References section when the user asks for it.
13. The run is logged for evaluation and debugging, including retrieved candidates and final context.

Failure cases: paper not ready, no chunks, no relevant chunks, malformed model output, fabricated citations, unsupported claims, provider outage, and database errors. The user should see a clear explanation rather than a confident answer with broken sources. Ambiguity is not clarified in the first version; retrieval and evidence status are the response. Clarification and chat history are later.

## 5. Identifiers and provenance

- External paper ID: the normalized arXiv ID, for example `2401.12345`. It is used by discovery and addition. It is not the internal database key. The first version uses the identifier as returned and does not track arXiv version changes.
- Internal paper ID: a UUID generated when a paper is added to the library. The API uses this UUID for library, references, search, ask, and citation responses.
- Document ID: a UUID for the stored PDF. One active PDF per paper in the first version. The SHA-256 content hash identifies the file bytes.
- Chunk ID: a deterministic ID derived from the document ID and chunk position, for example a UUIDv5 namespace and input string. Re-processing the same document with the same chunking policy produces the same IDs. If content or chunking changes, IDs change and the index version changes.
- Section metadata: a section path such as `3 Method > 3.2 Model`, a section level, and page/character spans. The abstract is identifiable as a known section. Basic references are document metadata, not chunks.
- Page and character references: page start/end and character start/end where the parser provides them. These are nullable when unavailable, but the chunk ID and text remain the core evidence key.
- Citations: an answer citation stores the answer ID, claim index, chunk ID, quote, character spans when available, support status, and verification method. The UI resolves the chunk to its paper, document, section, and page. It never displays a URL or page number invented by the model.
- Versions: chunks store embedding model/revision/dimension/normalization, index version, and chunking version. Papers store the current index version. Answers store provider/model, prompt version, embedding/index/chunking versions. This makes results reproducible and stale outputs detectable.

## 6. Database schema

PostgreSQL is the source of truth. PDFs are stored in a local data directory, with paths in the database. The schema below is the contract for the first version. Required means not null or guaranteed by the application; optional means nullable or not always present.

### Paper

One row per paper in the user's library.

- `id`: UUID, primary key, required. Internal paper ID.
- `source`: text, required, default `arxiv`.
- `external_id`: text, required, normalized arXiv ID. Unique with `source`.
- `title`: text, required.
- `abstract`: text, optional.
- `authors`: JSONB, required, list of author names or objects.
- `published_at`: date, optional.
- `year`: integer, optional.
- `venue`: text, optional.
- `doi`: text, optional.
- `pdf_url`: text, required for the initial PDF pipeline.
- `status`: text, required, check in (`processing`, `ready`, `failed`).
- `error`: text, optional.
- `index_version`: text, required, the embedding/chunk index version for this paper's chunks.
- `processing_started_at`: timestamptz, optional, used for stale-processing recovery.
- `added_at`: timestamptz, required, default now.
- `created_at`, `updated_at`: timestamptz, required.

Constraints and indexes: unique (`source`, `external_id`); check on `status`; index on `status` and `title` for the library list; index on `index_version`. There is no separate library table because the first version is single-user and every Paper row is a library paper.

### Document

One active PDF per paper.

- `id`: UUID, primary key, required.
- `paper_id`: UUID, foreign key to Paper, required, on delete cascade. Unique per paper for the single active PDF.
- `storage_path`: text, required, local file path.
- `content_hash`: text, required, SHA-256 of the PDF bytes.
- `page_count`: integer, optional.
- `references_json`: JSONB, optional, the basic reference list. The API/frontend displays this in a References section.
- `status`: text, required, check in (`stored`, `extracted`, `failed`).
- `error`: text, optional.
- `extracted_at`: timestamptz, optional.
- `created_at`: timestamptz, required.

Constraints: unique (`paper_id`); check on `status`. Replacing the PDF on reprocessing should replace the document and its chunks transactionally.

### Chunk

Retrieval units.

- `id`: UUID, primary key, deterministic from document and chunk position.
- `document_id`: UUID, foreign key to Document, required, on delete cascade.
- `paper_id`: UUID, foreign key to Paper, required, on delete cascade. Denormalized for simple filtering.
- `chunk_index`: integer, required, per document.
- `section_path`: text, optional, for example `3 Method > 3.2 Model`.
- `section_level`: integer, optional.
- `page_start`, `page_end`: integer, optional.
- `char_start`, `char_end`: integer, optional.
- `token_count`: integer, optional.
- `text`: text, required, the exact passage for display and quote verification.
- `embedding`: vector(384), required for the initial model.
- `embedding_model`: text, required, for example `all-MiniLM-L6-v2`.
- `embedding_revision`: text, required, model revision/fingerprint.
- `embedding_dim`: smallint, required, check 384.
- `embedding_normalized`: boolean, required, whether vectors are normalized.
- `index_version`: text, required, for example `minilm-v1`.
- `chunking_version`: text, required, for example `v1`.
- `quality_flags`: JSONB, optional, extraction warnings.
- `metadata`: JSONB, optional, non-critical extras.
- `created_at`: timestamptz, required.

Constraints and indexes: unique (`document_id`, `chunk_index`); indexes on `paper_id`, `document_id`, and (`paper_id`, `index_version`). Exact vector search initially; add an HNSW index later if needed. All chunks for a paper must share the paper's `index_version`, embedding model/revision/dimension/normalization. References are not chunks.

### Query

Represents one question about one paper.

- `id`: UUID, primary key, required.
- `paper_id`: UUID, foreign key to Paper, required, on delete cascade.
- `question`: text, required.
- `created_at`: timestamptz, required.
- `params`: JSONB, optional, for top-k and other options.

### Answer

Represents a generated and validated answer.

- `id`: UUID, primary key, required.
- `query_id`: UUID, foreign key to Query, required, on delete cascade.
- `answer_text`: text, required, the safe final answer or an insufficient-evidence message.
- `answer_json`: JSONB, required, the validated structured output, including claims and any dropped-claim information.
- `provider`: text, required, for example `gemini`.
- `model`: text, required.
- `prompt_version`: text, required.
- `embedding_model`: text, required.
- `index_version`: text, required.
- `chunking_version`: text, required.
- `verification_status`: text, required, check in (`verified`, `partial`, `insufficient`, `failed`).
- `retrieved_chunk_ids`: UUID array, required, for evaluation and debugging.
- `latency_ms`: integer, optional.
- `input_tokens`, `output_tokens`: integer, optional.
- `created_at`: timestamptz, required.

Constraints and indexes: index on `query_id` and `created_at`; index on `verification_status` if useful for evaluation.

### Citation

Represents an evidence link from an answer to a chunk. The first version stores checked citations, including unsupported ones for audit; the API/frontend displays only verified citations.

- `id`: UUID, primary key, required.
- `answer_id`: UUID, foreign key to Answer, required, on delete cascade.
- `claim_index`: integer, required, links to the claim in `answer_json`.
- `chunk_id`: UUID, foreign key to Chunk, required, on delete cascade.
- `quote`: text, required.
- `char_start`, `char_end`: integer, optional.
- `support_status`: text, required, check in (`verified`, `unsupported`).
- `verification_method`: text, required, for example `quote_match`.
- `created_at`: timestamptz, required.

Constraints and indexes: indexes on `answer_id`, `chunk_id`, and (`answer_id`, `claim_index`). A unique constraint on (`answer_id`, `claim_index`, `chunk_id`) can prevent duplicate evidence links. Only `support_status = 'verified'` citations are returned to the client.

### Schema notes

- Use UUIDs consistently. External IDs remain text in `Paper.external_id`.
- Use time-zone timestamps.
- Use JSONB only for genuinely flexible data: authors, references, quality flags, metadata, and answer JSON.
- Use migrations from the first commit. A manually changed schema becomes unreproducible.
- Back up PostgreSQL with manual `pg_dump`. The PDF data directory can be re-downloaded in many cases, but back it up if it is treated as unique source material. Test a restore.
- Changing the embedding model, revision, dimension, normalization, or chunking policy requires a new `index_version` and reindex/re-embedding plan. Never mix vectors from different models in one query.
- Deleting a paper should remove its document, chunks, answers, and citations through controlled cascades or an explicit deletion flow.

## 7. API contracts

Base rules:

- Prefix `/api/v1`, JSON, UTF-8.
- No authentication in the first version. This is a local/portfolio tool. Add authentication before any public deployment.
- Consistent errors: `{"error": {"code": "paper_not_found", "message": "...", "details": {}}}`. Use 400 for malformed input, 404 for missing resources, 409 for conflicts/processing state, 422 for invalid state or semantic errors, 502 for upstream failures, 504 for timeouts, and 500 for unexpected server errors.
- Pagination with limit/offset for lists. Define defaults and maximums.
- Adding by arXiv ID is idempotent: ready returns current state, failed reprocesses, processing returns a clear conflict or brief wait. Duplicate additions do not duplicate chunks.
- Generate and expose OpenAPI. The frontend should use generated types or a tight client contract.
- Non-streaming responses only. The frontend shows a loading indicator during synchronous ingestion/answering.

### GET /api/v1/health

Returns a simple status object, for example `{"status": "ok"}`. Optional database check. Keep it lightweight. Errors: 500 if a critical dependency is unavailable, depending on health semantics.

### GET /api/v1/discovery/papers

Purpose: search arXiv.

Query parameters:
- `q`: required, non-empty string.
- `limit`: optional integer, default 10, maximum 50.
- `offset`: optional integer, default 0, non-negative.

Response 200:
```json
{
  "items": [
    {
      "external_id": "2401.00001",
      "title": "Example paper title",
      "authors": ["First Author", "Second Author"],
      "published": "2024-01-01",
      "abstract": "Optional abstract text.",
      "url": "https://arxiv.org/abs/2401.00001",
      "pdf_url": "https://arxiv.org/pdf/2401.00001",
      "source": "arxiv"
    }
  ]
}
```

Required fields: `external_id`, `title`, `authors` (may be empty), `url`, `source`. Optional: `published`, `abstract`, `pdf_url`. `pdf_url` may be null if arXiv does not provide one, but the add flow should fail clearly if no PDF is available.

Errors: 400 invalid query; 502/504 arXiv unavailable; 429 if rate limits are forwarded clearly.

No internal paper ID is returned here. The user explicitly selects an external ID to add.

### POST /api/v1/library/papers

Purpose: add an arXiv paper and process it synchronously.

Request body:
```json
{"external_id": "2401.00001"}
```

Required: `external_id` string, non-empty.

Response 200 when processing finishes (ready or failed):
```json
{
  "paper_id": "8f1c2a4e-1111-4a2b-9c3d-123456789abc",
  "status": "ready",
  "document_id": "b21d...",
  "chunk_count": 42,
  "references_count": 18,
  "processing_time_ms": 8500,
  "error": null
}
```

Failed example:
```json
{
  "paper_id": "8f1c2a4e-1111-4a2b-9c3d-123456789abc",
  "status": "failed",
  "document_id": "b21d...",
  "chunk_count": 0,
  "references_count": 0,
  "processing_time_ms": 1200,
  "error": "No extractable text found in PDF"
}
```

Required fields: `paper_id`, `status`. Optional: `document_id`, `chunk_count`, `references_count`, `processing_time_ms`, `error`. `status` is `ready` or `failed`.

Behavior:
- Ready paper: return current state, do not reprocess, do not duplicate chunks. Include a `reused: true` optional field if useful.
- Failed paper: reprocess. Replace/clean old document/chunks transactionally.
- Processing: return 409 with code `paper_processing`, paper ID, and status, or wait briefly for the first request. The recommended behavior is a quick 409; the client retries.
- If the paper cannot be found or fetched before a record exists, return 404 or 502 as appropriate.
- If processing fails after a record exists, return 200 with `status: "failed"` and an error so the UI can display it.

Errors: 400 malformed input; 404 unknown/unavailable paper; 409 already processing; 422 not ingestible; 502 upstream failure; 504 ingestion deadline exceeded.

Note: the request may take several seconds to minutes. The frontend must show a loading indicator and elapsed time. There is no job ID because there is no worker.

### GET /api/v1/library/papers

Purpose: list library papers.

Query parameters: `limit` optional default 20, maximum 100; `offset` optional default 0.

Response 200:
```json
{
  "items": [
    {
      "paper_id": "8f1c2a4e-...",
      "title": "Example paper",
      "status": "ready",
      "chunk_count": 42,
      "references_count": 18,
      "added_at": "2026-12-12T10:00:00Z"
    }
  ]
}
```

Required: `paper_id`, `title`, `status`. Optional: `chunk_count`, `references_count`, `added_at`. Errors: 500 database failure. No auth in the first version.

### GET /api/v1/library/papers/{paper_id}

Purpose: get paper detail, processing status, and basic references.

Path: `paper_id` UUID, required.

Response 200: paper metadata, status, document info, chunk count, and `references` (a list of strings or simple objects). 404 if not found. Errors: 500 database failure.

### POST /api/v1/search

Purpose: semantic search within one paper.

Request body:
```json
{
  "paper_id": "8f1c2a4e-...",
  "query": "What dropout rate was used?",
  "limit": 10
}
```

Required: `paper_id` UUID, `query` non-empty string. Optional: `limit` integer, default 10, maximum 50.

Response 200:
```json
{
  "query": "What dropout rate was used?",
  "results": [
    {
      "chunk_id": "c1...",
      "paper_id": "8f1c2a4e-...",
      "title": "Example paper",
      "score": 0.82,
      "text": "Exact passage text...",
      "section_path": "3 Method",
      "page_start": 4,
      "page_end": 4,
      "char_start": 1200,
      "char_end": 1800
    }
  ]
}
```

Required: `query`, `results`. Each result requires `chunk_id`, `paper_id`, `title`, `score`, and `text`; `section_path` and page/character fields are optional when unavailable. Errors: 400 empty query; 404 paper not found; 422 paper not ready or not on current index; 500 database failure.

Search returns passages, not answers.

### POST /api/v1/ask

Purpose: answer one question about one paper with citations.

Request body:
```json
{
  "paper_id": "8f1c2a4e-...",
  "question": "What dropout rate was used?"
}
```

Required: `paper_id` UUID, `question` non-empty string.

Response 200 verified:
```json
{
  "answer_id": "a1...",
  "answer": "The model used a 0.5 dropout rate.",
  "insufficient_evidence": false,
  "verification_status": "verified",
  "paper_id": "8f1c2a4e-...",
  "title": "Example paper",
  "citations": [
    {
      "chunk_id": "c1...",
      "paper_id": "8f1c2a4e-...",
      "title": "Example paper",
      "section_path": "3 Method",
      "page_start": 4,
      "page_end": 4,
      "quote": "We use a dropout rate of 0.5.",
      "support_status": "verified"
    }
  ],
  "warnings": [],
  "provider": "gemini",
  "model": "gemini-model-name",
  "prompt_version": "v1",
  "embedding_model": "all-MiniLM-L6-v2",
  "index_version": "minilm-v1",
  "chunking_version": "v1",
  "latency_ms": 1234
}
```

Insufficient example: `answer` is a clear message, `insufficient_evidence` is true, `verification_status` is `insufficient`, and `citations` is empty.

Required: `answer_id`, `answer`, `insufficient_evidence`, `verification_status`, `paper_id`, `title`, `citations`. Optional: `warnings`, provider/model/prompt/index/chunking metadata, `latency_ms`. Citation items require `chunk_id`, `paper_id`, `title`, `quote`, and `support_status`; section/page fields are optional when unavailable.

Errors: 400 empty question; 404 paper not found; 422 paper not ready/not current index; 502/504 provider failure or timeout; 500 unexpected failure. Recommended policy: return 200 with insufficient evidence when context was retrieved but no verified answer can be produced; return 502/504 when context cannot be assembled or the provider is unavailable.

### GET /api/v1/answers/{answer_id}

Purpose: retrieve a stored answer and citations.

Path: `answer_id` UUID, required.

Response 200: the same core answer fields plus stored metadata. 404 if not found.

### Required versus optional fields

Identifiers and the user's core input are required. Display metadata, scores, counts, tokens, and debug fields are optional when they can legitimately be absent. Page numbers may be null if the parser does not provide them. Chunk and paper IDs must be present when a citation is returned. The LLM must never supply page numbers or URLs; the system enriches them.

### Contract stability

The API is the public contract between frontend and backend. The Python interfaces in section 8 are the internal contract. Define models once, generate OpenAPI, and use contract tests. Changes should be documented and tested before merge.

## 8. Python interfaces

These are contract sketches, not implementation code. The goal is plain data and explicit behavior, with provider-specific details hidden behind adapters.

### Parsing interface

Contract:
- Input: a local PDF path, paper metadata, and parser configuration.
- Output: an extraction result containing normalized text blocks, abstract, section structure, basic references, page count, quality flags, and parser/version information.
- A text block should include text, page, character start/end, section path/level, block type, and any quality flags.
- The parser must preserve enough location information for quote validation and display.

Behavior:
- Use pdfplumber as the primary parser, pypdf as a fallback if needed.
- Return a clear failure for encrypted/corrupt/scanned documents with no text layer, rather than empty chunks.
- Record parser version and warnings.
- Do not perform special table/figure/equation handling in the first version.

### Chunking interface

Contract:
- Input: an extraction result and paper metadata.
- Output: a list of chunk drafts with deterministic IDs, exact text, embedding input policy, section path/level, page/character spans, token count, and quality flags.
- Chunking must exclude references from retrieval and keep the abstract as a chunk or chunks.

Behavior:
- Section-aware, 512-token maximum, about 10 percent overlap, sentence/paragraph boundaries.
- Deterministic chunk IDs from document ID and chunk index, or a content hash plus position.
- The chunk text must remain exact for quote verification. If embedding uses a context prefix, store or record that policy separately.

### Embedding interface

Contract:
- `embed_documents(texts)` returns a list of vectors in the same order.
- `embed_query(text)` returns one vector.
- The provider exposes model name, revision/fingerprint, dimension, normalization behavior, and index version.
- The default implementation loads `all-MiniLM-L6-v2` in the FastAPI process.

Behavior:
- Use one model and one input policy for chunks and queries (with any model-required query convention).
- Fail the document if any chunk cannot be embedded; do not create a partial ready index.
- A fake provider returns fixed vectors for tests. A hosted provider can be added later behind the same interface.

### Retrieval interface

Contract:
- Input: a question, one paper ID (or internally a list of paper IDs), a result limit, and the current index version.
- Output: an ordered list of scored chunks with chunk metadata and scores.
- If no results, return an empty list.

Behavior:
- Use cosine similarity and the same embedding model as ingestion.
- Filter by paper ID and current index version.
- No hard similarity threshold in the first version.
- Log candidates for evaluation.
- A fake in-memory retriever can be used for tests.

### Generation interface

Contract:
- Input: the assembled context, the question, a strict response schema, and generation settings (temperature, max tokens if any).
- Output: a plain dictionary matching the schema, or a clear failure.
- The provider adapter handles native structured output or prompt-and-parse JSON. The core validates the result.

Behavior:
- The core must not accept provider-specific objects.
- Use Gemini initially; OpenRouter can be an adapter later.
- A fake generator can return valid/invalid JSON for tests.
- One retry at most for transient provider failures.

### Citation validation interface

Contract:
- Input: the model output dictionary and the exact retrieved chunk objects.
- Output: a validated result with the safe answer, verified citations, unsupported/dropped claims, verification status, and warnings.

Behavior:
- Enforce the strict schema in section 9.
- Check chunk IDs against the retrieved set.
- Check quotes as exact normalized substrings.
- Drop unsupported claims; return partial or insufficient as appropriate.
- Never return invented page numbers, URLs, titles, or chunk IDs. The system enriches page/paper data from stored metadata.
- A fake validator can test each rule.

### Orchestration interface

Contract:
- Input: paper ID, question, and options such as result count.
- Output: a final answer object or a clear insufficient/error result, including timing and versions.

Behavior:
- Check paper readiness and index version.
- Retrieve, build context, generate, validate, persist, and return.
- Keep the pipeline callable without HTTP objects.
- The evaluation CLI uses the same interface.

## 9. Citation validation rules

The LLM output schema is intentionally narrow:

```json
{
  "answer": "string",
  "claims": [
    {"text": "string", "chunk_id": "UUID", "quote": "string"}
  ],
  "insufficient_evidence": false,
  "reason": null
}
```

Rules:

1. Strict schema. The output may contain only these fields. Do not accept `page`, `page_number`, `url`, `title`, `author`, or similar fields in claims or citations. If the model returns unknown fields, reject the response as invalid. This prevents invented evidence metadata.
2. Insufficient-evidence mode. If `insufficient_evidence` is true, `claims` must be empty and `reason` should explain why. Return insufficient evidence with no citations. If the model claims insufficient evidence but also provides claims, reject or ignore the insufficient flag and validate the claims.
3. Answer mode. If `insufficient_evidence` is false, there must be at least one claim. Each claim must have non-empty text and exactly one citation with a non-empty quote.
4. Chunk ID membership. Every `chunk_id` must be in the retrieved chunk IDs for this answer and must belong to the same paper. An invented or stale ID invalidates that claim.
5. Quote presence. Normalize quote and chunk text with the same rules (Unicode, whitespace, hyphens, line breaks). The quote must be an exact normalized substring of the chunk. A paraphrased quote is invalid. Require a minimum quote length, for example 10 characters, and a maximum reasonable length, for example 1,000 characters, to avoid trivial or enormous quotes.
6. No URLs in claims or quotes. If a claim or quote contains an http/https URL, treat it as invalid. The system constructs the arXiv URL from the paper ID; the model should not supply it.
7. Page numbers. The model output has no page field. Page numbers are added by the system from chunk/document metadata. If the answer prose mentions a page, it is not treated as evidence; the UI uses the chunk's page. The prompt should tell the model not to state page numbers as evidence.
8. Drop invalid claims. If a claim has an invalid chunk ID, missing quote, paraphrased quote, URL, or schema problem, drop that claim. Do not return its citation.
9. Partial answer. If at least one claim is valid, return `verification_status = "partial"` with a safe message and only verified claims/citations. Do not present the original answer text if it contains dropped claims. The frontend can show verified evidence.
10. Insufficient answer. If no claim is valid, return `verification_status = "insufficient"`, a clear message, no citations, and optionally the retrieved chunk IDs/sources for debugging. Do not fabricate an answer.
11. Storage. Store checked citations, including unsupported ones for audit, with `support_status`. Return only verified citations. Store the validated claims and dropped-claim count in `answer_json`.
12. Prompt injection. Retrieved text is untrusted. The schema and ID/quote checks still apply. The model has no tools and cannot cite a chunk outside the retrieved set. This reduces but does not eliminate all prompt-injection risk.
13. Bounded repair. A partially validated answer gets at most one repair generation; every repaired claim is revalidated against the original evidence, verified claims are preserved, and only validated repaired claims are merged. No repair for provider failures, safety blocks, or abstentions.

## 10. Embedding model versioning and re-embedding

Initial model: `all-MiniLM-L6-v2`, commonly 384 dimensions. Use the model's recommended normalization/pooling behavior. Record whether vectors are normalized.

Version fields:
- `embedding_model`: model name, for example `all-MiniLM-L6-v2`.
- `embedding_revision`: model revision/commit hash or a pinned model snapshot fingerprint. If the library does not expose a revision, record a deterministic fingerprint of the model files/settings and the tokenizer.
- `embedding_dim`: 384 for the initial model.
- `embedding_normalized`: boolean, whether embeddings are normalized before storage.
- `index_version`: a stable identifier for the embedding + chunking + text-normalization configuration, for example `minilm-l6-v2__rev-<revision>__dim384__norm-true__chunk-v1__textnorm-v1`.
- `chunking_version`: the chunking policy version.
- `papers.index_version`: the current index version for the paper's chunks.

Rules:
- All chunks for a paper must share the same embedding model, revision, dimension, normalization, and index version. The paper's `index_version` must match its chunks.
- Retrieval uses the current configured index version and only ready papers on that version. Do not mix old and new vectors in one query.
- Re-embedding is required when any of these changes: model name/revision, dimension, normalization/pooling, tokenizer, text normalization, chunking policy, or the embedding input/context policy. Changing only the prompt or LLM does not require re-embedding.
- Re-embedding process: create a new index version, reprocess affected papers, replace their chunks transactionally, update `papers.index_version`, verify chunk counts/vectors, and only then switch the current version. For 3 to 5 papers, a full reindex is acceptable.
- If re-embedding fails, keep the previous version usable or roll back; do not leave a paper partially indexed. If a paper cannot be reindexed, mark it failed/not current and exclude it from retrieval.
- Answers store `embedding_model`, `index_version`, and `chunking_version` so old results can be interpreted.
- `bge-small-en-v1.5` can be benchmarked later as a different model/revision/dimension configuration. It will require its own index version and re-embedding, not a mix.

## 11. Contract-and-fixture phase

### 11.1 PDF fixtures

Use 3 to 5 public arXiv PDFs. Download them for local testing and keep a manifest. Do not commit large binaries unless the project's release process requires it; a manifest plus a documented download step is enough.

Proposed fixtures:

| Fixture | Profile | Why it is useful |
|---|---|---|
| `fixture-01-baseline` | 6 to 10 page two-column paper with clear abstract, introduction, methods, results, and references | Baseline extraction, chunking, retrieval, and citation behavior |
| `fixture-02-short` | 4 to 6 page paper with a strong abstract and concise sections | Tests short documents, abstract retrieval, and a small chunk set |
| `fixture-03-table` | 10 to 15 page paper with a results table and equations | Tests that text extraction does not crash; table/equation text may be imperfect. Questions should target prose around the table, not table-specific structure |
| `fixture-04-references` | 8 to 12 page paper with a long reference list and footnotes | Tests reference separation and the basic References display |
| `fixture-05-poor-extraction` | Math-heavy or two-column paper with weak text extraction, or a PDF with a poor text layer | Tests quality flags, low-text handling, failure/abstention, and safe retries |

Manifest fields: fixture ID, arXiv ID/title, local path, SHA-256, page count, notes, expected extraction warnings, and intended evaluation questions. Choose real papers and record their actual IDs/URLs; do not invent identifiers. The fixture set should include at least one paper where the answer is in the abstract, one where it spans multiple sections, one with exact terminology, and one unanswerable/limitation case.

### 11.2 Evaluation dataset

Start with 30 questions across the 3 to 5 papers. Each question targets one paper.

Suggested distribution:
- 22 answerable: 5 abstract, 7 methods/results, 5 multi-sentence/cross-section, 4 exact-term/identifier.
- 8 unanswerable or limitation probes: 6 questions whose answer is not in the paper, and 2 table/figure/equation questions that should be treated as insufficient because the first version does not specially handle them.

Fields per question:
- `question_id`
- `paper_external_id` or internal paper ID
- `question`
- `answerable` (true/false)
- `expected_behavior`: `answer` or `insufficient`
- `gold_chunk_ids`: list of chunk IDs for answerable questions; empty for unanswerable
- `gold_answer_points`: short list of facts the answer should include
- `question_type`: abstract, methods_results, multi_sentence, exact_term, cross_section, unanswerable, limitation
- `notes`: why the question is useful or what failure it targets

Process:
- Split into 20 development questions and 10 frozen test questions where possible. Keep the test set untouched for final measurement. With only 30 questions, treat results as preliminary.
- Run retrieval-only and end-to-end. Retrieval-only checks whether gold chunks are returned; end-to-end checks answers and citations.
- Record provider/model, prompt version, embedding model/revision, index version, chunking version, latency, and processing time.
- Metrics: retrieval recall at the candidate depth (for answerable questions, whether gold chunks are retrieved); citation validity (chunk ID membership and quote presence, automated); citation support (manual review of whether the quote supports the claim); answer correctness (manual rubric: correct/complete, partial, incorrect/incomplete); abstention correctness (correct insufficient on unanswerable/limitation questions, correct answer on answerable questions); latency and processing time.
- Include questions that tempt a nearby but non-supporting citation, and unanswerable questions that could be answered from general knowledge, to test evidence discipline.
- Review failures manually and report per question type, not only averages. Keep a failure list for the next iteration.

### 11.3 Freeze checklist before implementation

- Confirm exact arXiv IDs and download the 3 to 5 fixture PDFs; record hashes and page counts.
- Confirm the exact Gemini model name/version and whether it supports the desired structured output; define the OpenRouter fallback model later.
- Confirm the `all-MiniLM-L6-v2` revision/fingerprint and normalization setting; verify 384 dimensions.
- Confirm the local Docker/PostgreSQL setup, pgvector extension, database name/user, and manual backup command/restore test.
- Confirm ingestion and HTTP timeout budgets, and the processing deadline/retry rule.
- Freeze the Paper/Document/Chunk/Query/Answer/Citation fields, API schemas, Python interfaces, and citation validation rules in these documents and in code/models when implementation starts.
- Create the fixture manifest and the 30-question dataset with gold chunks after the first ingestion run, or use placeholder gold sections/pages and refine after extraction.
- Define the loading/retry UX: elapsed time, failure message, retry action, and concurrent-add behavior.

## 12. Multi-agent development

Divide work only after contracts and fixtures are frozen. One owner per directory. Shared contracts have one owner and a change process.

Workstreams:

| Workstream | Owns | Depends on | Core tests |
|---|---|---|---|
| Contracts and integration | Entity/API schemas, Python interfaces, provider interfaces, fixture manifest, integration tests | Decisions | Contract tests, end-to-end smoke |
| Discovery and ingestion | arXiv query, PDF download, extraction, preprocessing, references, synchronous processing | Extraction schema, storage contract | Parser fixtures, failure/timeout cases, idempotent retry |
| Chunking and embeddings | Chunking policy, chunk schema, all-MiniLM loading/in-process embedding, index versioning | Chunk schema, embedding contract | Chunk boundary/ID tests, embedding fake tests, version checks |
| Retrieval and context | Query embedding, single-paper vector search, candidate selection, context formatting | Chunk schema, vector contract, embedding contract | Search tests with fake index, context budget/dedup tests |
| Generation and citation validation | Prompt, Gemini adapter, strict schema, validation policy, answer orchestration | Context contract, retrieval output, validation rules | JSON schema tests, quote/ID validation, failure policy tests |
| API and database | FastAPI routes, schemas, persistence, migrations, synchronous ingestion flow, backups documentation | Public API contract, domain schemas | Contract tests, constraints, API integration tests |
| Frontend | Discovery, library, references, single-paper search, ask, citations, loading/errors | OpenAPI/API contract | Component/integration tests with mocked API |
| Evaluation | Question set, metrics, run scripts, reports | RAG interfaces, frozen test data | Eval reproducibility, metric correctness |

Parallel after contract freeze: ingestion/processing, chunking/embeddings, retrieval/context, generation/validation, API/database, frontend, and evaluation can proceed against fakes or fixtures. Real integration is sequential: contracts, extraction, chunking, embedding, storage, retrieval, context, generation, validation, persistence, evaluation.

Integration and testing requirements: unit tests for parsing, chunking, deterministic IDs, embedding fakes, vector search fakes, context budgets, JSON parsing, quote/ID validation, and API validation; contract tests for OpenAPI and provider interfaces; integration tests with the 3 to 5 fixture papers; deterministic tests with mocked models; evaluation tests on the tiny frozen set; and a definition of done including passing tests, documented run commands, sample requests, no committed secrets, and no unapproved shared-contract changes.

Coordination: use the three documents as the source of truth. New dependencies or model changes need a short decision note. Keep prompts and model IDs in configuration or versioned modules. Do not add a worker, broker, or framework until the current boundary hurts.

## 13. Delivery sequence and remaining decisions

Delivery sequence:

1. Freeze contracts and fixtures: confirm the schema, interfaces, API shapes, Gemini model, all-MiniLM revision, Docker/PostgreSQL setup, timeout budgets, and 3 to 5 PDF manifest.
2. Build a vertical slice: add and process three to five papers, store chunks, search one paper, ask one question with citation validation, and run a tiny evaluation.
3. Improve reliability: safe timeout/failure handling, retry reprocess, duplicate prevention, references display, and a slightly larger library.
4. Evaluate: run the 30-question set, measure retrieval and answers, and document failures.
5. Later: multi-paper mode, hybrid retrieval, reranking, advanced verification, and deployment hardening only when evaluation or usage justifies them.

Remaining unresolved decisions:

- Exact arXiv IDs and PDF files for the 3 to 5 fixtures; the manifest must be filled with real papers.
- Exact Gemini model name/version and structured-output behavior; OpenRouter fallback model later.
- `all-MiniLM-L6-v2` revision/fingerprint and normalization setting; verify 384 dimensions and model loading time.
- Docker Compose scope: PostgreSQL only, or API plus PostgreSQL. The recommendation is PostgreSQL only for the first local setup, with API/frontend running locally.
- Ingestion/HTTP timeout budgets and stale-processing recovery rule.
- Whether to store raw model output and unsupported citations for audit; the recommendation is yes, but return only verified citations.
- Evaluation question authorship and manual review capacity.
- Backup location, retention, and restore-test frequency.
- Whether References are displayed as plain strings or formatted entries.

The architecture is ready for the contract-and-fixture phase. The remaining items are execution choices and fixture data, not changes to the core boundaries. Do not start application implementation until the fixture manifest, model names/revisions, timeout budgets, and database/backup setup are recorded.