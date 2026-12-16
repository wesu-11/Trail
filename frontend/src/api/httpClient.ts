import type { TrailApi } from './client'
import { apiErrorFromResponse, ApiError } from './errors'
import type {
  AddPaperRequest,
  AskRequest,
  DiscoveryParams,
  PageParams,
  SearchRequest,
} from './types'

export interface HttpClientOptions {
  /** Defaults to VITE_API_BASE_URL or http://localhost:8000 */
  baseUrl?: string
  /** Injectable for tests. */
  fetchImpl?: typeof fetch
}

const API_PREFIX = '/api/v1'

function buildQuery(params: Record<string, string | number | undefined>): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) search.set(key, String(value))
  }
  const qs = search.toString()
  return qs ? `?${qs}` : ''
}

/**
 * Real HTTP implementation of TrailApi. Every path and body follows the
 * documented contracts in system-design.md §7; error envelopes become
 * ApiError instances with the server's code/message/details.
 */
export function createHttpClient(options: HttpClientOptions = {}): TrailApi {
  const baseUrl = (options.baseUrl ?? import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000').replace(/\/$/, '')
  const fetchImpl: typeof fetch = options.fetchImpl ?? globalThis.fetch.bind(globalThis)

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    let response: Response
    try {
      response = await fetchImpl(`${baseUrl}${path}`, {
        ...init,
        // Send/receive the HttpOnly anonymous session cookie on every
        // request so the backend scopes the library to this browser session.
        credentials: 'include',
        headers: {
          Accept: 'application/json',
          ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
          ...init?.headers,
        },
      })
    } catch {
      throw new ApiError(0, 'network_error', 'Could not reach the Trail API.')
    }

    let body: unknown = null
    try {
      body = await response.json()
    } catch {
      body = null
    }

    if (!response.ok) throw apiErrorFromResponse(response.status, body)
    return body as T
  }

  return {
    health: () => request(`${API_PREFIX}/health`),

    discovery: (params: DiscoveryParams) =>
      request(
        `${API_PREFIX}/discovery/papers${buildQuery({
          q: params.q,
          limit: params.limit,
          offset: params.offset,
        })}`,
      ),

    addLibraryPaper: (externalId: string) => {
      const body: AddPaperRequest = { external_id: externalId }
      return request(`${API_PREFIX}/library/papers`, {
        method: 'POST',
        body: JSON.stringify(body),
      })
    },

    listLibrary: (params: PageParams = {}) =>
      request(
        `${API_PREFIX}/library/papers${buildQuery({ limit: params.limit, offset: params.offset })}`,
      ),

    getPaper: (paperId: string) =>
      request(`${API_PREFIX}/library/papers/${encodeURIComponent(paperId)}`),

    deleteLibraryPaper: (paperId: string) =>
      request<void>(`${API_PREFIX}/library/papers/${encodeURIComponent(paperId)}`, {
        method: 'DELETE',
      }),

    searchPaper: (search: SearchRequest) =>
      request(`${API_PREFIX}/search`, { method: 'POST', body: JSON.stringify(search) }),

    ask: (ask: AskRequest) => request(`${API_PREFIX}/ask`, { method: 'POST', body: JSON.stringify(ask) }),

    getAnswer: (answerId: string) => request(`${API_PREFIX}/answers/${encodeURIComponent(answerId)}`),
  }
}
