/**
 * Request/response types for the Trail backend contracts.
 *
 * The source of truth is the backend FastAPI OpenAPI schema (see
 * `contracts/backendSchemas.ts`, snapshotted from `app.openapi()`); these
 * types mirror its component schemas field-for-field. Nothing else in the app
 * invents fields: `contract.test.ts` fails if these types and the mock
 * responses drift from the snapshot.
 */

// ---------------------------------------------------------------------------
// Shared error envelope
// ---------------------------------------------------------------------------

export interface ApiErrorEnvelope {
  error: {
    code: string
    message: string
    details?: Record<string, unknown>
  }
}

// ---------------------------------------------------------------------------
// GET /api/v1/health
// ---------------------------------------------------------------------------

export interface HealthResponse {
  /** Optional in the backend schema (defaults to "ok"). */
  status?: string
  /** Component availability, populated by /health/rag. */
  services?: Record<string, string>
}

// ---------------------------------------------------------------------------
// GET /api/v1/discovery/papers
// ---------------------------------------------------------------------------

export interface DiscoveryParams {
  /** Required, non-empty string. */
  q: string
  /** Optional integer, default 10, maximum 50. */
  limit?: number
  /** Optional integer, default 0, non-negative. */
  offset?: number
}

export interface DiscoveryItem {
  /** Normalized arXiv ID, e.g. "2401.00001". Not the internal database key. */
  external_id: string
  title: string
  /** Optional in the backend schema (defaults to an empty list). */
  authors?: string[]
  published?: string | null
  abstract?: string | null
  /** Required. */
  url: string
  /** Optional; may be null if arXiv does not provide one. */
  pdf_url?: string | null
  /** Optional in the backend schema (defaults to "arxiv"). */
  source?: string
}

export interface DiscoveryResponse {
  items: DiscoveryItem[]
}

// ---------------------------------------------------------------------------
// POST /api/v1/library/papers
// ---------------------------------------------------------------------------

export interface AddPaperRequest {
  external_id: string
  force?: boolean
}

export type AddPaperStatus = 'queued' | 'processing' | 'ready' | 'failed'

export interface AddPaperResponse {
  /** Internal UUID created when the paper record is created. */
  paper_id: string
  job_id?: string | null
  /** Required. Final status after the synchronous processing request. */
  status: AddPaperStatus
  document_id?: string | null
  chunk_count?: number
  references_count?: number
  processing_time_ms?: number | null
  error?: string | null
  /** Optional; true when an already-ready paper was returned without reprocessing. */
  reused?: boolean | null
}

// ---------------------------------------------------------------------------
// GET /api/v1/library/papers
// ---------------------------------------------------------------------------

export type PaperStatus = 'queued' | 'processing' | 'ready' | 'failed'

export type IngestionJobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'

export interface IngestionJobInfo {
  job_id: string
  paper_id: string
  status: IngestionJobStatus
  attempts?: number
  max_attempts?: number
  force?: boolean
  enqueued_at?: string | null
  started_at?: string | null
  finished_at?: string | null
  run_after?: string | null
  last_error_code?: string | null
  last_error?: string | null
  processing_time_ms?: number | null
}

export interface PageParams {
  /** Optional integer. Defaults/maxima are documented per endpoint. */
  limit?: number
  offset?: number
}

export interface LibraryItem {
  /** Required. */
  paper_id: string
  /** Required. */
  title: string
  /** Required. */
  status: PaperStatus
  chunk_count?: number
  references_count?: number
  added_at?: string | null
}

export interface LibraryResponse {
  items: LibraryItem[]
}

// ---------------------------------------------------------------------------
// GET /api/v1/library/papers/{paper_id}
// ---------------------------------------------------------------------------

/**
 * References are a list of arbitrary JSON values in the backend schema
 * (`list[Any]`); the documented ingestion output is "a list of strings or
 * simple objects", which `lib/format.ts` formats and anything else renders
 * safely.
 */
export type Reference = unknown

/** Nested document metadata returned by `GET /library/papers/{paper_id}`. */
export interface DocumentInfo {
  /** Required. */
  document_id: string
  /** Required. Backend document status: stored | extracted | failed. */
  status: string
  page_count?: number | null
  content_hash?: string | null
  parser_name?: string | null
  parser_version?: string | null
  warnings?: string[]
  extracted_at?: string | null
  error?: string | null
}

/**
 * `GET /api/v1/library/papers/{paper_id}` response, matching the backend
 * `PaperDetail` schema exactly. Document metadata is nested under `document`;
 * there is no `url`, `sections`, `references_count` or `processing_time_ms`.
 */
export interface PaperDetail {
  // Required
  paper_id: string
  external_id: string
  source: string
  title: string
  status: PaperStatus
  index_version: string
  // Paper metadata
  abstract?: string | null
  /** `list[Any]` in the backend schema; normalized for display by lib/authors.ts. */
  authors?: unknown[]
  published_at?: string | null
  year?: number | null
  venue?: string | null
  doi?: string | null
  pdf_url?: string | null
  error?: string | null
  processing_started_at?: string | null
  added_at?: string | null
  updated_at?: string | null
  // Document info
  document?: DocumentInfo | null
  job?: IngestionJobInfo | null
  // Counts and references
  chunk_count?: number
  references?: Reference[]
}

// ---------------------------------------------------------------------------
// POST /api/v1/search
// ---------------------------------------------------------------------------

export interface SearchRequest {
  /** Required UUID. */
  paper_id: string
  /** Required, non-empty. */
  query: string
  /** Optional integer, default 10, maximum 50. */
  limit?: number
}

export interface SearchResult {
  /** Required. */
  chunk_id: string
  /** Required. */
  paper_id: string
  /** Required. */
  title: string
  /** Required cosine similarity score. */
  score: number
  /** Required exact passage text. */
  text: string
  section_path?: string | null
  page_start?: number | null
  page_end?: number | null
  char_start?: number | null
  char_end?: number | null
}

export interface SearchResponse {
  /** Required. */
  query: string
  /** Required; may be empty. */
  results: SearchResult[]
}

// ---------------------------------------------------------------------------
// POST /api/v1/ask  and  GET /api/v1/answers/{answer_id}
// ---------------------------------------------------------------------------

export type VerificationStatus = 'verified' | 'partial' | 'insufficient' | 'failed'

export interface AskRequest {
  /** Required UUID. */
  paper_id: string
  /** Required, non-empty. */
  question: string
}

export interface Citation {
  /** Required. */
  chunk_id: string
  /** Required. */
  paper_id: string
  /** Required. */
  title: string
  section_path?: string | null
  page_start?: number | null
  page_end?: number | null
  /** Document-relative offset of the quote in the paper text (null if unknown). */
  char_start?: number | null
  /** Document-relative end offset of the quote in the paper text (null if unknown). */
  char_end?: number | null
  /** Required exact quote from the chunk. */
  quote: string
  /** Required. Only verified citations are returned to clients. */
  support_status: 'verified' | 'unsupported'
}

export interface AskResponse {
  /** Required. */
  answer_id: string
  /** Required; safe answer text or an insufficient-evidence message. */
  answer: string
  /** Required. */
  insufficient_evidence: boolean
  /** Required. */
  verification_status: VerificationStatus
  /** Required. */
  paper_id: string
  /** Required. */
  title: string
  /** Required; empty for insufficient answers. */
  citations: Citation[]
  warnings?: string[]
  provider?: string | null
  model?: string | null
  prompt_version?: string | null
  embedding_model?: string | null
  index_version?: string | null
  chunking_version?: string | null
  latency_ms?: number | null
}
