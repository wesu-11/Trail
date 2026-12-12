/**
 * Request/response types for the Trail backend contracts.
 *
 * These mirror `docs/architecture/system-design.md` §7 (API contracts) exactly:
 * required vs optional fields follow the documented shapes. The only loosely
 * specified response is `GET /library/papers/{paper_id}` ("paper metadata,
 * status, document info, chunk count, and references"); `PaperDetail` below is
 * the frontend's typed projection of that description. If the backend differs,
 * adjust this file only — nothing else in the app invents fields.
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
  status: string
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

/**
 * An author as the backend may return it: a plain display string, or a simple
 * object (arXiv metadata is name-based; `given`/`family` are accepted because
 * the contract only commits to "authors (may be empty)"). Normalized for
 * display by `lib/authors.ts`.
 */
export type Author =
  | string
  | { name: string }
  | { given?: string; family?: string }

export interface DiscoveryItem {
  /** Normalized arXiv ID, e.g. "2401.00001". Not the internal database key. */
  external_id: string
  title: string
  /** May be empty. */
  authors: Author[]
  published?: string | null
  abstract?: string | null
  /** Required. */
  url: string
  /** Optional; may be null if arXiv does not provide one. */
  pdf_url?: string | null
  /** Required, e.g. "arxiv". */
  source: string
}

export interface DiscoveryResponse {
  items: DiscoveryItem[]
}

// ---------------------------------------------------------------------------
// POST /api/v1/library/papers
// ---------------------------------------------------------------------------

export interface AddPaperRequest {
  external_id: string
}

export type AddPaperStatus = 'ready' | 'failed'

export interface AddPaperResponse {
  /** Required. Internal UUID created when the paper record is created. */
  paper_id: string
  /** Required. Final status after the synchronous processing request. */
  status: AddPaperStatus
  document_id?: string | null
  chunk_count?: number
  references_count?: number
  processing_time_ms?: number
  error?: string | null
  /** Optional; present when an already-ready paper was returned without reprocessing. */
  reused?: boolean
}

// ---------------------------------------------------------------------------
// GET /api/v1/library/papers
// ---------------------------------------------------------------------------

export type PaperStatus = 'processing' | 'ready' | 'failed'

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
  added_at?: string
}

export interface LibraryResponse {
  items: LibraryItem[]
}

// ---------------------------------------------------------------------------
// GET /api/v1/library/papers/{paper_id}
// ---------------------------------------------------------------------------

export interface SectionInfo {
  /** Section path, e.g. "3 Method > 3.2 Model". */
  path: string
  level?: number
  chunk_count?: number
  page_start?: number | null
  page_end?: number | null
}

export interface ReferenceObject {
  title?: string
  authors?: string[] | string
  year?: number | string
  venue?: string
  doi?: string
  url?: string
  raw?: string
  [key: string]: unknown
}

/** References are "a list of strings or simple objects" (system-design §7). */
export type Reference = string | ReferenceObject

export interface PaperDetail {
  // Required
  paper_id: string
  title: string
  status: PaperStatus
  // Paper metadata
  source?: string
  external_id?: string
  authors?: Author[]
  abstract?: string | null
  published?: string | null
  year?: number | null
  venue?: string | null
  doi?: string | null
  /** arXiv abs URL, when the backend provides one. */
  url?: string | null
  pdf_url?: string | null
  error?: string | null
  added_at?: string
  index_version?: string
  // Document info
  document_id?: string | null
  document_status?: string | null
  page_count?: number | null
  // Counts and timing
  chunk_count?: number
  references_count?: number
  processing_time_ms?: number
  // Structure
  sections?: SectionInfo[]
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
  provider?: string
  model?: string
  prompt_version?: string
  embedding_model?: string
  index_version?: string
  chunking_version?: string
  latency_ms?: number
}
