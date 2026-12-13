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

/**
 * One long-lived client per mode. Keeping both instances (instead of only the
 * active one) means switching Mock ↔ Real and back preserves the mock's
 * in-memory library, answers and processing state.
 */
const clients: Partial<Record<ApiMode, TrailApi>> = {}

export function getApi(mode: ApiMode = getApiMode()): TrailApi {
  const existing = clients[mode]
  if (existing) return existing
  const api: TrailApi = mode === 'real' ? createHttpClient() : createMockClient()
  clients[mode] = api
  return api
}
