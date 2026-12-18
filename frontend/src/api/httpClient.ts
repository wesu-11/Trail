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
  /**
   * Explicit API origin. Injectable for tests; the app itself leaves this
   * unset so the environment decides (relative in production, the local
   * FastAPI URL in development — see below).
   */
  baseUrl?: string
  /** Injectable environment for tests. Defaults to `import.meta.env`. */
  env?: ApiClientEnv
  /** Injectable for tests. */
  fetchImpl?: typeof fetch
}

/** The slice of Vite's env this client acts on. */
export interface ApiClientEnv {
  readonly PROD?: boolean
  readonly DEV?: boolean
  readonly VITE_API_BASE_URL?: string
}

/**
 * Browser-facing API base URL.
 *
 * - Production builds use relative URLs (`''`): requests go to the same
 *   Cloudflare Pages origin under `/api/v1/...`, where the Pages Function
 *   proxies them server-side to Railway (`TRAIL_API_ORIGIN`). The session
 *   cookie is therefore first-party and persists in every browser, and the
 *   Railway URL is never a browser-facing build-time dependency — a stale
 *   `VITE_API_BASE_URL` pointing at Railway is ignored in production.
 * - Development keeps talking straight to the local FastAPI backend:
 *   `VITE_API_BASE_URL` when set, otherwise `http://localhost:8000`.
 *   The Pages Function is not involved locally (`npm run dev`).
 *
 * An explicit `baseUrl` always wins (used by tests and embedders).
 */
export function resolveApiBaseUrl(explicitBaseUrl?: string, env?: ApiClientEnv): string {
  if (explicitBaseUrl !== undefined) return explicitBaseUrl.replace(/\/+$/, '')
  // Direct `import.meta.env.PROD` access (rather than via the injectable
  // `env` object): Vite statically replaces it in production builds, so
  // this guard folds to the relative base URL and the development-only
  // fallback below is eliminated from the production bundle entirely.
  // The injectable env exists for tests, which run with PROD=false and
  // exercise the branches below.
  if (import.meta.env.PROD) return ''
  const effectiveEnv = env ?? import.meta.env
  if (effectiveEnv.PROD) return ''
  return (effectiveEnv.VITE_API_BASE_URL ?? 'http://localhost:8000').replace(/\/+$/, '')
}

const API_PREFIX = '/api/v1'

/**
 * True for aborts requested by the caller (navigation, unmount, superseded
 * request).  They are cancellation, not a network failure, so they must reach
 * React Query / the component unchanged instead of becoming a network_error
 * banner.
 */
export function isAbortError(error: unknown, signal?: AbortSignal | null): boolean {
  if (signal?.aborted) return true
  return (
    typeof error === 'object' &&
    error !== null &&
    (error as { name?: unknown }).name === 'AbortError'
  )
}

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
  const baseUrl = resolveApiBaseUrl(options.baseUrl, options.env)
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
    } catch (error) {
      if (isAbortError(error, init?.signal)) throw error
      throw new ApiError(0, 'network_error', 'Could not reach the Trail API.')
    }
    if (init?.signal?.aborted) throw new DOMException('Aborted', 'AbortError')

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

    discovery: (params: DiscoveryParams, signal?: AbortSignal) =>
      request(
        `${API_PREFIX}/discovery/papers${buildQuery({
          q: params.q,
          limit: params.limit,
          offset: params.offset,
        })}`,
        { signal },
      ),

    addLibraryPaper: (externalId: string, signal?: AbortSignal) => {
      const body: AddPaperRequest = { external_id: externalId }
      return request(`${API_PREFIX}/library/papers`, {
        method: 'POST',
        body: JSON.stringify(body),
        signal,
      })
    },

    getIngestionJob: (jobId: string, signal?: AbortSignal) =>
      request(`/api/v1/library/jobs/${encodeURIComponent(jobId)}`, { signal }),

    retryLibraryPaper: (paperId: string, signal?: AbortSignal) =>
      request(`/api/v1/library/papers/${encodeURIComponent(paperId)}/retry`, {
        method: 'POST',
        signal,
      }),

    listLibrary: (params: PageParams = {}, signal?: AbortSignal) =>
      request(
        `${API_PREFIX}/library/papers${buildQuery({ limit: params.limit, offset: params.offset })}`,
        { signal },
      ),

    getPaper: (paperId: string, signal?: AbortSignal) =>
      request(`${API_PREFIX}/library/papers/${encodeURIComponent(paperId)}`, {
        signal,
      }),

    deleteLibraryPaper: (paperId: string, signal?: AbortSignal) =>
      request<void>(`${API_PREFIX}/library/papers/${encodeURIComponent(paperId)}`, {
        method: 'DELETE',
        signal,
      }),

    searchPaper: (search: SearchRequest, signal?: AbortSignal) =>
      request(`${API_PREFIX}/search`, {
        method: 'POST',
        body: JSON.stringify(search),
        signal,
      }),

    ask: (ask: AskRequest, signal?: AbortSignal) =>
      request(`${API_PREFIX}/ask`, {
        method: 'POST',
        body: JSON.stringify(ask),
        signal,
      }),

    getAnswer: (answerId: string, signal?: AbortSignal) =>
      request(`${API_PREFIX}/answers/${encodeURIComponent(answerId)}`, { signal }),
  }
}
