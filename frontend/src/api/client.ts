import { createHttpClient } from './httpClient'
import { getApiMode, type ApiMode } from './mode'
import { createMockClient } from './mock/mockClient'
import type {
  AddPaperResponse,
  AskRequest,
  AskResponse,
  DiscoveryParams,
  DiscoveryResponse,
  HealthResponse,
  LibraryResponse,
  PageParams,
  PaperDetail,
  SearchRequest,
  SearchResponse,
} from './types'

/**
 * The single frontend contract for talking to the Trail backend.
 * One implementation talks HTTP (`httpClient`), one serves fixtures
 * (`mockClient`). Components only ever see this interface, so switching from
 * mock responses to the real backend is a mode change, not a code change.
 */
export interface TrailApi {
  /** GET /api/v1/health */
  health(): Promise<HealthResponse>
  /** GET /api/v1/discovery/papers?q=&limit=&offset= */
  discovery(params: DiscoveryParams): Promise<DiscoveryResponse>
  /** POST /api/v1/library/papers — synchronous, may take several seconds. */
  addLibraryPaper(externalId: string): Promise<AddPaperResponse>
  /** GET /api/v1/library/papers?limit=&offset= */
  listLibrary(params?: PageParams): Promise<LibraryResponse>
  /** GET /api/v1/library/papers/{paper_id} */
  getPaper(paperId: string): Promise<PaperDetail>
  /** POST /api/v1/search — semantic passages within one paper. */
  searchPaper(request: SearchRequest): Promise<SearchResponse>
  /** POST /api/v1/ask — one question about one paper, with citations. */
  ask(request: AskRequest): Promise<AskResponse>
  /** GET /api/v1/answers/{answer_id} */
  getAnswer(answerId: string): Promise<AskResponse>
}

/** One client instance per mode so mock state and connections stay stable. */
let cached: { mode: ApiMode; api: TrailApi } | null = null

export function getApi(mode: ApiMode = getApiMode()): TrailApi {
  if (cached && cached.mode === mode) return cached.api
  const api: TrailApi = mode === 'real' ? createHttpClient() : createMockClient()
  cached = { mode, api }
  return api
}
