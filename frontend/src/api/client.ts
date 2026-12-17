import { createHttpClient } from './httpClient'
import type {
  AddPaperResponse,
  AskRequest,
  AskResponse,
  DiscoveryParams,
  DiscoveryResponse,
  HealthResponse,
  IngestionJobInfo,
  LibraryResponse,
  PageParams,
  PaperDetail,
  SearchRequest,
  SearchResponse,
} from './types'

/**
 * The single frontend contract for talking to the Trail backend.
 * Components only ever see this interface; the application implementation is
 * the HTTP client in `httpClient.ts`.
 *
 * Every network method accepts an optional `AbortSignal`: React Query passes
 * its per-query signal so navigation/unmount cancels in-flight reads, and
 * manual flows (Ask/Search) abort superseded requests.  Aborts surface as
 * AbortError, never as a network_error ApiError.
 */
export interface TrailApi {
  /** GET /api/v1/health */
  health(): Promise<HealthResponse>
  /** GET /api/v1/discovery/papers?q=&limit=&offset= */
  discovery(params: DiscoveryParams, signal?: AbortSignal): Promise<DiscoveryResponse>
  /** POST /api/v1/library/papers — accepts durable background ingestion. */
  addLibraryPaper(externalId: string, signal?: AbortSignal): Promise<AddPaperResponse>
  /** GET /api/v1/library/jobs/{job_id} */
  getIngestionJob(jobId: string, signal?: AbortSignal): Promise<IngestionJobInfo>
  /** POST /api/v1/library/papers/{paper_id}/retry */
  retryLibraryPaper(paperId: string, signal?: AbortSignal): Promise<AddPaperResponse>
  /** GET /api/v1/library/papers?limit=&offset= */
  listLibrary(params?: PageParams, signal?: AbortSignal): Promise<LibraryResponse>
  /** GET /api/v1/library/papers/{paper_id} */
  getPaper(paperId: string, signal?: AbortSignal): Promise<PaperDetail>
  /** DELETE /api/v1/library/papers/{paper_id} — current session's copy only. */
  deleteLibraryPaper(paperId: string, signal?: AbortSignal): Promise<void>
  /** POST /api/v1/search — semantic passages within one paper. */
  searchPaper(request: SearchRequest, signal?: AbortSignal): Promise<SearchResponse>
  /** POST /api/v1/ask — one question about one paper, with citations. */
  ask(request: AskRequest, signal?: AbortSignal): Promise<AskResponse>
  /** GET /api/v1/answers/{answer_id} */
  getAnswer(answerId: string, signal?: AbortSignal): Promise<AskResponse>
}

/** One long-lived HTTP client for the whole application. */
let api: TrailApi | null = null

export function getApi(): TrailApi {
  api ??= createHttpClient()
  return api
}
