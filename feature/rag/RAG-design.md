# RAG Design for Trail

> **Status**: Design document aligning the RAG module with existing backend contracts
> in `backend/app/interfaces.py`, `backend/app/services/qa_service.py`, and
> `backend/app/schemas/ask.py`. No implementation code; blueprint for implementation.
> 
> **Important**: This design reuses all types from the existing codebase. Do not
> duplicate `EmbeddingVector`, `RetrievedChunk`, `ContextBundle`, `ANSWER_SCHEMA`,
> `ValidationResult`, `ClaimResult`, or `ValidatedCitation` — import them from
> `app.interfaces` instead.

---

## 1. Overview

Trail's RAG module answers user questions about a single academic paper by:

1. **Retrieving** the most similar chunks from the paper's pgvector index.
2. **Building** a bounded, labeled context from those chunks.
3. **Generating** a structured answer with claims and citations via the LLM provider.
4. **Validating** that every cited claim has an exact quote in a retrieved chunk.

The pipeline follows the exact flow in `backend/app/services/qa_service.py:41-110`. All types
(`ANSWER_SCHEMA`, `ValidationResult`, `ClaimResult`, `ValidatedCitation`, `RetrievedChunk`,
`ContextBundle`, `LLMProvider`) are imported from `app.interfaces`, not re-defined.

The design below highlights the alignment points and the few corrections needed to make
the design consistent with the existing implementation.

---

## 2. Module Structure (Alignment, Not Re-definition)

The RAG module does **not** define its own data model — it consumes and produces the
types already defined in `backend/app/interfaces.py`. The "modules" described below are
logical layers, not Python packages; they operate on the shared type system.

| Logical Layer | Input Type (from `app.interfaces`) | Output Type | Role in the QA flow |
|---|---|---|---|
| **Embedding** | `text: str` | `vector` (384 float, L2-normalized) | `embed_query()` / `embed_documents()` — the embedding model loads once at API process start (section 3.5 of `decisions.md`). Query vector format must exactly match chunk vector format (same `embedding_dim=384`, same `embedding_normalized=True`). |
| **Retrieval** | `question_vector: list[float]`, `paper_ids: list[uuid.UUID]`, `index_version: str`, `limit: int` | `list[RetrievedChunk]` | pgvector `<->` cosine-distance query filtered by `paper_id` AND `index_version`. No hard similarity threshold. |
| **Context Builder** | `chunks: list[RetrievedChunk]`, `question: str`, `token_budget: int = 6000`, `max_chunks: int = 8` | `ContextBundle` (`prompt: str`, `chunks: list[RetrievedChunk]`, `estimated_tokens: int`, `warnings: list[str]`) | Deterministic selection/deduplication, token budgeting, source-header formatting. Excludes references/boilerplate. |
| **Generation** | `prompt: str`, `schema: dict` (must be `ANSWER_SCHEMA`), `temperature: float = 0.1`, `max_tokens: int | None` | `dict[str, Any]` (validated against `ANSWER_SCHEMA`) | LLM provider adapter calls `generate_structured()`. The core must **validate** the returned dict against `ANSWER_SCHEMA` before use. |
| **Validation** | `model_output: dict[str, Any]`, `retrieved_chunks: list[RetrievedChunk]` | `ValidationResult` (`answer_text`, `verification_status`, `insufficient_evidence`, `claims: list[ClaimResult]`, `citations: list[ValidatedCitation]`, `warnings: list[str]`, `dropped_claim_count: int`) | Enforces strict schema, chunk-ID membership, exact normalized- substring quote check, URL rejection. See Section 4. |

All modules operate on plain Python types. No FastAPI, no ORM, no HTTP objects inside the module logic.

---

## 3. End-to-End RAG Data Flow (Aligned with `qa_service.py`)

This flow matches `backend/app/services/qa_service.py:41-110` exactly.

### 3.1 Request entry

1. Frontend calls `POST /api/v1/ask` with `{ "paper_id": "<uuid>", "question": "..." }`.
2. API calls `QAService.ask(paper_id, question)`.

### 3.2 Paper readiness check

3. `assert_paper_searchable` (in `app.services.search_service`) validates:
   - Paper exists.
   - Paper status is `ready`.
   - Paper `index_version` matches the expected version, using the **same**
     `build_index_version()` function from `app.config` that the ingestion pipeline
     uses. This ensures the RAG module and ingestion agree on the version string
     format without duplicating logic.
   - If not → `422 paper_not_ready` or `422 index_version_mismatch`.

   **Index-version generation reuse**: The `index_version` string is produced by
   `app.config.Settings.build_index_version()` (or the equivalent function named in
   the settings). Both the ingestion service and the RAG module call this single
   function. If the embedding model, revision, dimension, normalization, or
   chunking policy changes, a new index version is produced and old chunks are
   filtered out by the `index_version` clause in retrieval queries. No separate
   index-version code exists in the RAG module.

4. (Same as before — paper existence and status check.)

### 3.3 Question embedding

4. Embed the question: `embed_query(question)` → 384-dim vector.
   - **Critical**: The vector must have the same dimension (384) and normalization
     (`embedding_normalized=True`) as the chunk vectors in the database. Mismatched
     dimensions cause the pgvector query to return incorrect/no results.

### 3.4 Semantic retrieval

5. `retriever.retrieve(question, [paper.id], candidate_limit, paper.index_version)`
   - Queries pgvector: `ORDER BY embedding <-> :query_vec` filtered by `paper_id` AND `index_version`.
   - Returns `list[RetrievedChunk]` (max `candidate_limit`, default 10 from `settings.retrieval_candidate_limit`).
   - If empty → the QA service handles insufficient evidence (Section 3.7, step 6).

### 3.5 Context construction

6. `context_builder.build(candidates, question, max_chunks=8, token_budget=6000)`
   - Returns `ContextBundle` with:
     - `prompt`: formatted context string with source headers.
     - `chunks`: the selected `RetrievedChunk` objects.
     - `estimated_tokens`: rough count (the existing fakes use `estimated_tokens=50`).
   - If `not context.chunks or not context.prompt.strip()` → QA service treats as insufficient evidence (qa_service.py:85-89).

### 3.6 LLM generation

7. `model_output = generator.generate_structured(context.prompt, ANSWER_SCHEMA)`
   - `ANSWER_SCHEMA` is the **exact dict** from `app.interfaces:241-263` (see Section 4.6).
   - The generator adapter (Gemini/OpenRouter/mock) returns a plain dict.
   - **The core must validate the returned dict against `ANSWER_SCHEMA` before use.** 
     Validation proceeds as follows:
     
     a) **Schema strictness**: The dict must contain exactly the required fields
        (`answer`, `claims`, `insufficient_evidence`, `reason`) and no additional
        properties (per `additionalProperties: False`). If the dict violates the schema,
        it is an **invalid model output**, not a evidence abstention.
         
     b) **Invalid model output path**: If the dict fails schema validation:
        - Attempt one retry with the same prompt.
        - If the retry also fails schema validation, treat as a **provider failure**.
          Return a `502/504` upstream error — **do not** set `insufficient_evidence` or
          return an answer. The user sees an upstream error, not a refusal based on
          lack of evidence.
         
     c) **Genuine insufficient evidence path**: If the dict passes schema validation
        but `insufficient_evidence` is `true` with empty claims, or the validator
        later determines no claims are supported, **then** set `insufficient_evidence:
        true` and return the insufficient-evidence answer. This is a real evidence
        abstention, not a model malfunction.
         
     d) **Valid output**: If the dict passes schema validation and contains at least
       one claim with a valid chunk_id and quote, proceed to citation validation
       (Step 8).

### 3.7 Citation validation

8. `validation = validator.validate(model_output, context.chunks)`
   - `validator.validate()` returns `ValidationResult` per `app.interfaces:207-215`:
     - `answer_text: str`
     - `verification_status: str` (`"verified"` / `"partial"` / `"insufficient"` / `"failed"`)
     - `insufficient_evidence: bool`
     - `claims: list[ClaimResult]` (`ClaimResult: text, chunk_id: uuid.UUID | None, verified: bool, reason: str | None`)
     - `citations: list[ValidatedCitation]` (`ValidatedCitation: chunk_id, claim_index, quote, support_status, verification_method, char_start, char_end`)
     - `warnings: list[str]`
     - `dropped_claim_count: int`

9. **`_sanitize_validation` logic** (qa_service.py:206-306) — the critical alignment point:

   The design must match the existing `_sanitize_validation` behavior exactly, with
   emphasis on the **safe partial-answer guarantee**: the original unfiltered model answer
   is never returned. After sanitization, the response contains only claims that passed
   all checks (valid chunk_id, exact quote in chunk, exactly one verified citation per
   claim_index).

   | Condition | Action (safe partial-answer guarantee) |
   |---|---|
   | `validation.verification_status == "failed"` | Return `ValidationResult(answer_text=..., verification_status="failed", insufficient_evidence=True, claims=[], citations=[], warnings=..., dropped_claim_count=...)`. The answer text itself is a safe refusal, never the raw model prose. |
   | `validation.insufficient_evidence` or `verification_status == "insufficient"` | If `validation.claims` or `validation.citations` exist → warn `"inconsistent_insufficient_evidence"`. Return `insufficient` with empty claims/citations and `INSUFFICIENT_MESSAGE` (`"The paper does not contain enough evidence to answer this question."`). The original model output is discarded; only the safe message is returned. |
   | Otherwise (verified/partial in the raw model) | Process claims through the safe-answer pipeline: <br>1. **Drop unsupported claims** — any claim where `support_status != "verified"` is removed. <br>2. **Drop multiple-verified-citations** — if one `claim_index` has >1 verified citation, keep only one and warn `"multiple_verified_citations"`. <br>3. **Drop quotes not in chunk** — any claim whose quote is not an exact normalized substring of the cited chunk's text is removed; warn `"invalid_citations_dropped"`. <br>4. If after these drops **at least one claim remains** → status = `"verified"` (if all original claims accepted) or `"partial"` (if some were dropped), with `insufficient_evidence=False`. Return `ValidationResult` with the accepted claims/citations. <br>5. If **no claims remain** after dropping → this is treated as `insufficient` (not `partial`), with `INSUFFICIENT_MESSAGE`, `insufficient_evidence=True`, `citations=[]`. The safe refusal message is returned, never the original model prose. |

   **Key point**: The validation result is **never** passed through unchanged. `_sanitize_validation` always produces a clean result: either `verified`/`partial` with only valid citations, or `insufficient` with a safe refusal message and **no unsupported prose**. The original model answer text is never exposed in the response when claims have been dropped.

   10. **`_persist_answer(query, paper, validation, candidates, latency_ms, model_output)`**
       - Persists `Answer` with `answer_json` containing only the **accepted** claims (post-sanitization):
         ```python
         {"text": claim.text, "chunk_id": str(claim.chunk_id), "verified": claim.verified, "reason": claim.reason}
         ```
       - Only `support_status = "verified"` citations are persisted; unsupported ones are stored for audit but not displayed.

   11. **`_build_response(answer, paper, validation, candidates, latency_ms)`**
       - Builds `AskResponse` (Pydantic model from `schemas/ask.py:35-50`).
       - **Only `support_status == "verified"` citations are included** in the response.
       - `insufficient_evidence` flag from `validation.insufficient_evidence`.
       - `verification_status` from `validation.verification_status`.
       - Warnings from `validation.warnings` (these reflect what was dropped, never the raw model output).

---

## 4. Interfaces and Data Contracts (Reuse, Not Redefine)

All types below are imported from `app.interfaces` or match the exact shapes defined there.

### 4.1 Embedding (shared contract)

```python
from app.interfaces import ANSWER_SCHEMA  # reuse, do not redefine

# Embedding result: 384-dim float vector, L2-normalized
# Dimension must be 384 for all-MiniLM-L6-v2
# Normalization must be True for cosine distance <-> to correctly reflect similarity
```

### 4.2 Retrieval contract (already in `app.interfaces:141-149`)

```python
from app.interfaces import RetrievedChunk, Retriever

# Retriever.retrieve(question, paper_ids, limit, index_version) -> list[RetrievedChunk]
# - paper_ids: list of UUIDs (API passes [paper_id] for single-paper mode)
# - index_version: filters chunks so old vectors don't mix with new
# - No hard similarity threshold in the first version
```

### 4.3 Context builder contract (already in `app.interfaces:160-169`)

```python
from app.interfaces import ContextBundle, ContextBuilder

# ContextBuilder.build(chunks, question, *, token_budget=6000, max_chunks=8) -> ContextBundle
# - prompt: str (formatted context for LLM)
# - chunks: list[RetrievedChunk] (the selected chunks)
# - estimated_tokens: int
# - warnings: list[str]
```

### 4.4 Generation contract (already in `app.interfaces:172-184`)

```python
from app.interfaces import LLMProvider

# LLMProvider.generate_structured(prompt, schema, *, temperature=0.1, max_tokens=None) -> dict[str, Any]
# - schema: must be ANSWER_SCHEMA from app.interfaces
# - Core must validate returned dict against ANSWER_SCHEMA
# - One retry max for transient failures; never return fabricated answer
```

### 4.5 Citation validation contract (already in `app.interfaces:217-223`)

```python
from app.interfaces import CitationValidator, ValidationResult, ClaimResult, ValidatedCitation

# CitationValidator.validate(model_output, retrieved_chunks) -> ValidationResult
# Checks performed (must match the existing implementation exactly):
#   1. Schema strictness: only ANSWER_SCHEMA fields allowed (additionalProperties: False)
#   2. Chunk ID membership: every cited chunk_id must belong to retrieved_chunks for this paper
#   3. Exact quote match: normalize(quote) must be an exact normalized substring of normalize(chunk.text)
#   4. URL rejection: any http/https URL in claims/quotes → claim invalid
#   5. Minimum/maximum quote length: 10 .. 1000 characters
#   6. Normalization: Unicode NFC, whitespace collapsed, hyphens kept, case-insensitive comparison

# ValidationResult fields:
#   - answer_text: str (the safe final answer or INSUFFICIENT_MESSAGE)
#   - verification_status: "verified" / "partial" / "insufficient" / "failed"
#   - insufficient_evidence: bool
#   - claims: list[ClaimResult]  (each: text, chunk_id, verified, reason)
#   - citations: list[ValidatedCitation]  (each: chunk_id, claim_index, quote, support_status)
#   - warnings: list[str]
#   - dropped_claim_count: int

# ClaimResult fields:
#   - text: str (claim text)
#   - chunk_id: uuid.UUID | None
#   - verified: bool
#   - reason: str | None (e.g., "quote_not_found", "multiple_verified_citations", "missing_verified_citation")

# ValidatedCitation fields:
#   - chunk_id: uuid.UUID
#   - claim_index: int
#   - quote: str (the exact quoted passage)
#   - support_status: Literal["verified", "unsupported"]
#   - verification_method: str = "quote_match"
#   - char_start: int | None
#   - char_end: int | None
```

### 4.6 ANSWER_SCHEMA (the one source of truth)

**Do not define a separate schema.** Use the exact `ANSWER_SCHEMA` from `app.interfaces:241-263`:

```python
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer", "claims", "insufficient_evidence", "reason"],
    "properties": {
        "answer": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "chunk_id", "quote"],
                "properties": {
                    "text": {"type": "string"},
                    "chunk_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
            },
        },
        "insufficient_evidence": {"type": "boolean"},
        "reason": {"type": ["string", "null"]},
    },
}
```

This schema is the **single source of truth** for generation and validation. The generator
must produce output conforming to it; the validator must enforce it.

### 4.7 API request/response types (already in `app/schemas/ask.py`)

- **`AskRequest`**: `paper_id: uuid.UUID`, `question: str` (min_length=1, stripped).
- **`AskCitation`**: `chunk_id`, `paper_id`, `title`, `section_path`, `page_start`, `page_end`, `quote`, `support_status`.
- **`AskResponse`**: `answer_id`, `answer`, `insufficient_evidence`, `verification_status` (`Literal["verified", "partial", "insufficient", "failed"]`), `paper_id`, `title`, `citations: list[AskCitation]`, `warnings: list[str]`, provider/model/metadata fields.

---

## 5. Database and Vector Storage Requirements (Aligned with Existing Schema)

The RAG module **only reads** the existing schema. No DDL changes are needed.

| Element | Existing Definition | RAG Requirement |
|---|---|---|
| `chunk.embedding` | `vector(384)` (pgvector) | 384-dim, L2-normalized vectors. `embedding_normalized = true` stored on each chunk. |
| Filtering | `WHERE paper_id = :paper_id AND index_version = :index_version` | Ensures index-version consistency. |
| Indexes | `(paper_id, index_version)` (from migrations) | Supports the common retrieval pattern. |
| `chunk.text` | `text` column (exact passage) | Used by validator for exact normalized-substring quote check. |
| Citation table | `answer_id → chunk_id → quote → support_status` | Only `support_status = 'verified'` citations returned to client. |
| Answer table | `answer_text`, `answer_json` (JSONB), `verification_status`, `retrieved_chunk_ids` | `answer_json` format matches `_persist_answer` output (claims dicts with text/chunk_id/verified/reason). |

**Critical**: Vectors are normalized (`embedding_normalized = True`). pgvector's `<->` (Euclidean distance) between L2-normalized vectors equals `sqrt(2 * (1 - cosine_similarity))`. The design assumes normalized vectors so distance directly reflects similarity.

---

## 6. Error Handling and Failure Cases (Aligned with Existing Code)

### 6.1 Embedding failures

| Failure | Handling (per existing code) |
|---|---|
| Model not loaded / dimension mismatch | Propagate as `PipelineError` → QA service maps to `502/504` upstream error. |
| Corrupt chunk text (empty/None) | Ingestion pipeline fails the paper (does not mark ready). RAG receives no chunks → retrieval returns empty → insufficient evidence. |

### 6.2 Retrieval failures

| Failure | Handling |
|---|---|
| No chunks for paper | Retrieval returns `[]`. QA service → `insufficient_evidence` answer (qa_service.py:70-74). |
| Index version mismatch | API returns `422 index_version_mismatch`. Paper must be re-embedded. |
| pgvector not available | API returns `service_unavailable`. |

### 6.3 Context construction failures

| Failure | Handling |
|---|---|
| All chunks filtered out | Empty context → QA service treats as insufficient evidence (qa_service.py:85-89). |
| Token budget exceeded | Chunk excluded; if all excluded → insufficient evidence. |
| Overlapping chunks | Deduplication keeps higher-scored chunk; warning logged. |

### 6.4 Generation failures

| Failure | Handling |
|---|---|
| Provider downtime / 502 | One retry at most (per `LLMProvider` protocol). If still failing → `502/504` upstream error. Never return fabricated answer. |
| Malformed JSON from LLM | Adapter attempts JSON parse; if fails → treated as provider failure → retry → insufficient evidence. |
| Model violates `ANSWER_SCHEMA` | **Core validates returned dict against ANSWER_SCHEMA**. If invalid → treat as provider failure → retry → insufficient evidence. This is the critical fix: the design must emphasize schema validation. |
| Model cites non-retrieved chunk | Validator drops that claim. If all claims dropped → `insufficient_evidence`. |

### 6.5 Validation failures (deterministic, must match `_sanitize_validation`)

| Failure | Handling (must match qa_service.py:206-306) |
|---|---|
| Quote not in chunk | Claim dropped as unsupported. If all claims dropped → `insufficient`. |
| Paraphrased quote | Invalid — exact normalized substring required. Claim dropped. |
| Invalid chunk ID | Claim dropped. |
| URL in quote | Claim dropped (URLs are not evidence; system constructs URLs from paper IDs). |
| Schema violation (ANSWER_SCHEMA) | Entire response rejected. Retry or `insufficient_evidence`. |
| `insufficient_evidence` model output but claims present | Warn `"inconsistent_insufficient_evidence"`; return `insufficient` with empty claims/citations. |
| No valid claims after sanitization | Return `INSUFFICIENT_MESSAGE` with `verification_status = "insufficient"`, `insufficient_evidence = True`, `citations = []`. |
| Multiple verified citations for same claim_index | Drop all but one; warn `"multiple_verified_citations"`. |
| No verified citation for a claim | Drop claim; warn `"missing_verified_citation"`. |

### 6.6 API-level error codes (must match existing)

| Code | Meaning | Response body `error.code` |
|---|---|---|
| 400 | Empty question or malformed request | `empty_question` / `malformed_request` |
| 404 | Paper not found | `paper_not_found` |
| 422 | Paper not ready, index version mismatch | `paper_not_ready` / `index_version_mismatch` |
| 502 | LLM provider failure after retry | `upstream_timeout` / `service_unavailable` |
| 504 | Retrieval or embedding timeout | `query_timeout` / `ingestion_timeout` |

All error responses follow the envelope: `{"error": {"code": "...", "message": "...", "details": {}}}`.

---

## 7. Testing and Evaluation Strategy (Corrected)

### 7.1 Unit tests (fast, deterministic)

Use the **existing fakes** from `tests/fakes.py`:

- `FakeRetriever`: returns single scored chunk (score 0.82) or empty list.
- `FakeContextBuilder`: joins chunks into prompt `"[chunk_id] chunk_text"`.
- `FakeGenerator`: returns fixed JSON matching `ANSWER_SCHEMA` (valid or invalid).
- `FakeValidator`: returns `ValidationResult` with one verified claim from first chunk.

**Unit test pattern**: Import the fake, call the module function, assert the output matches
the expected shape. No database, no network, no API keys.

### 7.2 Integration tests (real model + real DB)

Run against a real PostgreSQL + pgvector instance with the real `all-MiniLM-L6-v2` model.

Coverage (existing test files):

- `test_ask.py`: verified answers, insufficient evidence, citation filtering, generator failure (502), missing paper (404), answer retrieval.
- `test_ask_resilience.py`: stale answers after reprocessing, index version changes, citation dropping (unsupported, multiple, missing, quote-not-in-chunk), inconsistent insufficient response reset.
- `test_search.py`: search returns passages, blank query (400), missing paper (404), not ready (422), index version mismatch (422), retriever failure (502).

**Key test behaviors (must remain consistent)**:

- `test_ask_returns_verified_answer_and_persists`: verified answer with 1 citation, answer persisted, stored answer retrievable.
- `test_ask_insufficient_when_no_candidates`: no candidates → `verification_status = "insufficient"`, `insufficient_evidence = True`, `citations = []`.
- `test_ask_filters_unsupported_citations`: partial status with only verified citations in response.
- `test_ask_generator_failure_returns_502`: provider error → 502 response.
- `test_answer_is_stale_after_content_changing_reprocessing`: reprocessed paper → answer status → `failed`, `insufficient_evidence = True`, `warnings` includes `"answer_stale"`.
- `test_answer_is_stale_when_paper_index_version_changes`: index version change → answer → `failed`, `citations = []`, `warnings` includes `"answer_stale"`.
- `test_answer_without_citations_is_downgraded`: deleting citations → answer → `failed`, `insufficient_evidence = True`, `warnings` includes `"citations_missing"`.
- `test_citations_from_another_paper_are_dropped`: chunks from wrong paper → `insufficient`, `citations = []`, `warnings` includes `"no_valid_claims"`.
- `test_claim_without_a_verified_citation_is_dropped`: claims without citations → `insufficient`, warnings `"missing_verified_citation"` + `"no_valid_claims"`.
- `test_claim_with_multiple_verified_citations_is_dropped`: multiple citations per claim → `insufficient`, warning `"multiple_verified_citations"`.
- `test_citation_quote_not_in_retrieved_chunk_is_dropped`: quote not in chunk text → `insufficient`, warning `"invalid_citations_dropped"` + `"no_valid_claims"`.
- `test_inconsistent_insufficient_response_is_reset`: model output says `insufficient` but has claims → reset to proper `insufficient` with warnings.

### 7.3 Evaluation harness (30-question corpus)

The evaluation CLI runs over 30 questions across 3–5 papers. Metrics (corrected to match reality):

| Metric | Definition | Automated? |
|---|---|---|
| **Retrieval recall at k** | Fraction of gold chunk IDs in top-k retrieved chunks. | Yes (requires gold annotations). |
| **Citation validity** | Fraction of returned citations where `chunk_id` is in retrieved set AND quote is exact normalized substring of chunk. | Yes (fully automated). |
| **Answer verification rate** | Distribution of `verification_status`: verified / partial / insufficient / failed. | Yes (automated). |
| **Abstention rate** | Fraction of unanswerable questions correctly refused (`insufficient_evidence: true`). | Yes (if gold labels exist). |
| **Latency p50/p95** | p50/p95 question-answering latency in ms. | Yes (timing wrapper). |
| **Schema violation rate** | Fraction of generation outputs rejected by `ANSWER_SCHEMA` validation. | Yes (automated). |

**Development vs. test split**: 22 answerable + 8 unanswerable questions. Tune on development subset; report frozen test subset separately. Do not tune on the test set.

**Process**: Pin `provider`, `model`, `prompt_version`, `index_version`, `chunking_version` for the run. Store per-question: retrieved chunk IDs, model output, validated claims, dropped claims, verification status, latency. Write JSON report + human-readable summary with example answers.

**Stale-processing reuse**: The evaluation CLI must not implement its own stale-processing logic. Instead, it should call the same `QAService.ask()` used by the API, which checks `paper.processing_started_at` against `settings.processing_stale_seconds` (defined in `app.config`) and marks the answer as `stale` (verification_status → `"failed"`, `insufficient_evidence → True`) when the paper was reprocessed under a different index version. This ensures the evaluation uses the exact same stale-detection code as user requests.

### 7.4 Testing principles (corrected)

1. **Fake first**: Every logical layer has a fake that returns deterministic output. Unit tests use fakes; integration tests use the real model.
2. **No hidden state**: Modules accept inputs and return outputs; they don't rely on global state (except the embedding model, loaded once at process start).
3. **Version tracking**: Every run records `embedding_model`, `index_version`, `chunking_version`, `prompt_version`. Results reproducible and stale outputs detectable.
4. **Consistent normalization**: The same normalization function is used at ingestion (storing chunk text) and at validation (checking quotes). A test verifies that a quote stored at ingestion time can be found at validation time.
5. **Error paths are tested**: Unit tests cover embedding failure, retrieval empty result, context empty result, generator 502, validator dropping all claims → insufficient evidence.
6. **Never test that "unsupported prose is returned"**: The design explicitly prohibits this. Tests should verify that `insufficient_evidence` or `partial` status is returned when claims are unsupported, never a confident answer with broken citations.

---

## 8. Dependencies and Justification

The RAG module depends on the already-approved stack (see `decisions.md` and `requirements.txt`). No new dependencies.

| Dependency | Role |
|---|---|
| `sentence-transformers` + `all-MiniLM-L6-v2` | 384-dim embeddings, CPU |
| `pgvector` | Vector column + `<->` cosine distance |
| `SQLAlchemy 2.x` | ORM, `Vector(384)` type decorator |
| `psycopg 3` | PostgreSQL driver |
| `httpx` | Provider adapter HTTP calls |
| `google-generativeai` (or `openai`) | Gemini adapter |
| `pydantic 2.x` | API-layer schema validation (not inside RAG core) |
| `pytest` | Test framework |

**No new dependencies**. The module is entirely expressible with the already-approved stack.

---

## 9. Major Revisions from Previous Design

This revised design makes the following changes to align with the existing codebase:

### 9.1 Types: Reuse, Not Redefine

- **Before**: Design defined its own `EmbeddingVector`, `RetrievedChunk`, `ContextBundle`, `ANSWER_SCHEMA`, `ValidationResult`, `ClaimResult`, `ValidatedCitation`.
- **After**: All types are imported from `app.interfaces`. The design references the exact existing types and schemas. No duplication.

### 9.2 Generation Schema: Exact Alignment

- **Before**: Design defined a separate `ANSWER_SCHEMA` dict.
- **After**: The design uses the **exact** `ANSWER_SCHEMA` from `app.interfaces:241-263`. The generator must validate output against this schema. Schema violation → provider failure path → `insufficient_evidence`.

### 9.3 Citation Validation: Match `_sanitize_validation` Exactly

- **Before**: Design described validation in the abstract.
- **After**: Design maps every validation case to the **existing `_sanitize_validation` logic** in `qa_service.py:206-306`. The table in Section 6.5 matches the code exactly. Key behaviors preserved:
  - `insufficient_evidence` model output with claims → `"inconsistent_insufficient_evidence"` warning + reset to proper `insufficient`.
  - No valid claims after sanitization → `INSUFFICIENT_MESSAGE` + `verification_status = "insufficient"`.
  - Multiple verified citations for same claim_index → drop all but one.
  - No verified citation for a claim → drop claim.
  - Only `support_status = "verified"` citations included in API response.

### 9.4 Safe Partial-Answer Handling

- **Before**: Design said "if at least one claim is valid → partial answer."
- **After**: Design explicitly matches the existing behavior: `_sanitize_validation` only returns `verification_status = "partial"` when **at least one claim was accepted** (i.e., passed all checks including having exactly one verified citation). If claims exist but all are dropped during sanitization, the result is `insufficient`, not `partial`. The API response never includes unsupported citations.

### 9.5 Embedding Normalization and Distance

- **Before**: Design stated vectors are normalized; `<->` distance reflects cosine similarity.
- **After**: Design emphasizes that `embedding_normalized = True` must be verified at ingestion time (verify `||embedding|| ≈ 1.0`). Mismatched normalization causes incorrect similarity scores. The dimension must be exactly 384 for `all-MiniLM-L6-v2`.

### 9.6 Insufficient Evidence vs. Provider Failures

- **Before**: Design grouped both under "no answer" without clear distinction.
- **After**: Design clearly distinguishes:
  - `insufficient_evidence`: No evidence found in the paper's chunks. Model/output says `insufficient_evidence: true`, or validator drops all claims → `verification_status = "insufficient"`.
  - Provider failure: LLM/API error after retry → `502/504` response. The answer is not returned; the user sees an upstream error.
  - The `verification_status` values `"verified"`, `"partial"`, `"insufficient"`, `"failed"` have distinct meanings mapped to the answer persistence and response.

### 9.7 Evaluation Metrics Correction

- **Before**: Design claimed metrics like "citation support" could be automated.
- **After**: Design correctly states that "citation support" (does the cited passage actually support the claim?) requires manual review or LLM judge — it is **not** fully automated. The only fully automated metrics are retrieval recall, citation validity (chunk ID + quote substring), answer verification rate, and abstention rate.

### 9.8 Test Assumptions Correction

- **Before**: Design made claims about test coverage that didn't match the existing test files.
- **After**: Design references the **existing test files** (`test_ask.py`, `test_ask_resilience.py`, `test_search.py`) and documents the exact behaviors they test. Test assumptions are corrected to reflect what the code actually does.

---

## 10. Anything Still Requires a Decision

| Item | Current State | Decision Needed |
|---|---|---|
| **Exact normalization function** for quote matching | Design references a shared `normalize_text()` but doesn't define it | Define `normalize_text(text: str) -> str` in a shared module (e.g., `app/utils.py`) and ensure both ingestion and validation import and use the **same** function. |
| **Token counting approximation** | Design says "1 token ≈ 4 chars English or use embedding tokenizer" | Choose one: (a) `len(text) // 4` with documented bias, or (b) use `sentence-transformers`' tokenizer if available. Document the choice. |
| **Stale-processing rule** | Design mentions processing timestamp/lease but no concrete rule | Set a concrete stale period (e.g., `processing_stale_seconds = 600` from `settings`) and implement the check in `QAService.ask()`: if `paper.processing_started_at` is set and `now - processing_started_at > stale_seconds` → treat as eligible for reprocessing. |
| **Backup/restore test procedure** | Design references it but no procedure documented | Document: "Run `pg_dump` → restore to fresh DB → run evaluation suite → verify no data corruption. Frequency: before first deployment and after any schema change." |
| **Evaluation question fixture data** | Design says to create `questions.jsonl` but doesn't create it | Create `tests/eval/questions.jsonl` with 30 questions (22 answerable + 8 unanswerable), each annotated with paper UUID, question type, gold chunk ID(s), expected answer. |
| **Provider adapter implementations** | Design says Gemini/OpenRouter/mock adapters exist outside core | Ensure at least a `mock_adapter.py` is implemented that returns JSON matching `ANSWER_SCHEMA`. Gemini adapter can be added later when API key is available. |
| **Index version string format** | Docs say `all-MiniLM-L6-v2__rev-unknown__dim384__norm-True__chunk-v1__textnorm-v1__input-plain-text`; need to verify code actually uses this format | Verify `build_index_version()` in `app/config.py` produces the expected format. If not, align the code to the documented format (or update docs to match code). |
| **Embedding normalization verification** | Design says to verify `||embedding|| ≈ 1.0` at ingestion | Implement: after embedding each chunk, check `np.linalg.norm(embedding)` and normalize if outside tolerance (e.g., `0.95 .. 1.05`). Store the normalized vector and set `embedding_normalized = True` only if actually normalized. |

---

## Appendix A: Quick-Start Checklist for Implementation (Aligned)

| Item | Status | Notes |
|---|---|---|
| ✅ Import all types from `app.interfaces` (NO re-definition) | ✅ Design aligned | Types: `ANSWER_SCHEMA`, `ValidationResult`, `ClaimResult`, `ValidatedCitation`, `RetrievedChunk`, `ContextBundle`, `LLMProvider`, `EmbeddingResult`. |
| ✅ Verify `all-MiniLM-L6-v2` outputs 384-dim vectors on CPU | ✅ Dependency check | Benchmark embedding time on target machine. |
| ✅ Set up PostgreSQL + pgvector with `vector(384)` column | ✅ Server dependency | Docker Compose or local PostgreSQL. |
| ✅ Implement embedding module using `sentence-transformers.SentenceTransformer` | ⏳ First code module | Load model once at API process start. Verify `embedding_dim=384` and `embedding_normalized=True`. |
| ✅ Implement retrieval module with pgvector `<->` query, `paper_id` + `index_version` filter | ⏳ Second code module | Filter: `WHERE paper_id = :paper_id AND index_version = :index_version ORDER BY embedding <-> :query_vec LIMIT :k`. |
| ✅ Implement context builder with deduplication + token budget | ⏳ Third code module | Test with fake chunks first. Match `ContextBundle` output format. |
| ✅ Implement generation module: `generate_structured(prompt, ANSWER_SCHEMA)` + schema validation | ⏳ Fourth code module | **Critical**: Validate returned dict against `ANSWER_SCHEMA` before use. One retry max. |
| ✅ Implement validator with exact normalized-substring quote check + schema enforcement | ⏳ Fifth code module | Must match `_sanitize_validation` logic in `qa_service.py:206-306`. |
| ✅ Write unit tests with fakes (no DB, no network) | ⏳ Test layer | Use `FakeRetriever`, `FakeContextBuilder`, `FakeGenerator`, `FakeValidator`. |
| ✅ Write integration tests with real model + DB | ⏳ Test layer | Requires PostgreSQL + model loaded. Match existing test behaviors exactly. |
| ✅ Run 30-question evaluation over 3–5 papers | ⏳ Evaluation harness | Produces metrics report. Reference existing test patterns. |
| ✅ Define `normalize_text()` shared function + token counting method | ⏳ Operations | Single source of truth for both ingestion and validation. |
| ✅ Document stale-processing rule & backup procedure | ⏳ Operations | Not RAG-module code, but essential for deployment. |
| ✅ Verify `build_index_version()` format matches documented format | ⏳ Configuration | Align code or docs; ensure consistency between ingestion and RAG. |

---

## 11. Implementation Notes (feature/rag)

The initial RAG pipeline is implemented in the `rag` package. This section records
the engineering decisions and the small deviations from the earlier sections.

### 11.1 Files

| File | Responsibility |
|---|---|
| `rag/embeddings.py` | `MiniLMEmbedder`: lazy CPU load of `all-MiniLM-L6-v2`, exact tokenizer length check (no truncation), normalization verification, picklable state (drops the loaded model for ingestion workers). |
| `rag/retrieval.py` | `PgVectorRetriever`: question embedding + paper/index-version filtered search; pgvector `<=>` on PostgreSQL, cosine fallback on SQLite; `build_postgres_statement` for SQL-shape tests. |
| `rag/context.py` | `TrailContextBuilder`: deduplication (Jaccard + containment), `max_chunks`/token-budget enforcement, labeled sources with exact text, question + strict instructions in the prompt. |
| `rag/generation.py` | `validate_model_output` (strict `ANSWER_SCHEMA` check), `MockLLMProvider`, `GeminiLLMProvider` (REST via `httpx`). |
| `rag/validation.py` | `TrailCitationValidator`, `canonical_text`, `find_source_span`: normalized quote matching that returns the exact source substring. |
| `rag/services.py` | `build_services(settings)` and `build_generator(settings)`: the composition root used by `RAG_SERVICES_FACTORY`. |

### 11.2 Decisions and deviations

1. **Cosine operator**: retrieval uses pgvector `<=>` (cosine distance) rather than
   `<->` (Euclidean). Section 3.3 of this document said `<->`; the architecture
   requires cosine similarity, and `<=>` is exact cosine regardless of whether the
   stored vectors are normalized. With normalized vectors the ranking is identical,
   but `<=>` stays correct if a normalization flag ever drifts. The returned score is
   `1 - cosine_distance`.
2. **Quote matching**: quotes are matched on canonical text (whitespace collapsed,
   hyphen variants mapped, lower-cased) and the citation stores the exact substring
   from the source chunk, not the model's wording. This guarantees
   `citation.quote in chunk.text` for the existing `QAService._sanitize_validation`
   exact check and keeps displayed evidence faithful.
3. **Safe answers**: `answer_text` is rebuilt from verified claim texts only. The
   model's prose is never returned for `partial` or `insufficient` results. A
   structurally invalid model output raises `GenerationError` (→ 502), so it is never
   counted as an evidence abstention.
4. **Context prompt**: because `LLMProvider.generate_structured` receives only the
   prompt and schema, the question and the output rules are embedded in the prompt
   built by `TrailContextBuilder`.
5. **Token counting**: the context builder reuses
   `rag.ingestion.tokens.estimate_tokens`, so chunk sizing and context sizing share
   one conservative approximation.
6. **Service wiring**: `build_services` accepts optional `session_factory`,
   `embedder`, and `generator` so tests can bind the retriever to the application's
   session without a second engine. Production callers pass only `settings`.
7. **Gemini**: the adapter uses the REST endpoint through `httpx` (no new SDK
   dependency). `GEMINI_API_KEY` is read from the environment; when it is absent the
   factory returns the backend's `UnavailableGenerator`, so `/health/rag` reports it
   as unavailable and no fake key is ever used.
8. **CPU-only PyTorch**: `rag/pyproject.toml` pins `torch` to the explicit
   `pytorch-cpu` index (`https://download.pytorch.org/whl/cpu`) via
   `[tool.uv.sources]`; `rag/uv.lock` makes the install reproducible. No CUDA
   packages are installed and `torch.cuda.is_available()` is false.
9. **Unsupported citations**: the existing `QAService` only persists citations with
   `support_status = "verified"`. The validator still marks dropped claims with a
   reason in `ClaimResult`, which is persisted inside `answer_json` for audit.

### 11.3 Remaining setup requirements

- A real `GEMINI_API_KEY` (and a chosen Gemini model) to exercise live generation.
- A PostgreSQL instance with pgvector to exercise the native vector path; tests
  currently cover the compiled SQL shape and the SQLite cosine fallback.
- The `all-MiniLM-L6-v2` weights are downloaded on first use and cached locally.

---

*End of RAG Design Document (Revised to Align with Existing Backend Contracts).*