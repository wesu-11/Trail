import type { ApiErrorEnvelope } from './types'

/**
 * Normalized API error. Every failure that reaches the UI — HTTP error
 * envelopes, network failures, unexpected shapes — becomes an ApiError so the
 * UI can show a code, a message, and a retry affordance consistently.
 *
 * The documented envelope is: {"error": {"code", "message", "details"}}.
 */
export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly details: Record<string, unknown>

  constructor(status: number, code: string, message: string, details: Record<string, unknown> = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.details = details
  }
}

function isEnvelope(body: unknown): body is ApiErrorEnvelope {
  if (typeof body !== 'object' || body === null) return false
  const err = (body as { error?: unknown }).error
  if (typeof err !== 'object' || err === null) return false
  return typeof (err as { code?: unknown }).code === 'string'
}

/** Build an ApiError from a non-2xx HTTP response body (or a fallback). */
export function apiErrorFromResponse(status: number, body: unknown): ApiError {
  if (isEnvelope(body)) {
    const { code, message, details } = body.error
    return new ApiError(status, code, message, details ?? {})
  }
  return new ApiError(status, defaultCodeForStatus(status), `Request failed with status ${status}.`)
}

function defaultCodeForStatus(status: number): string {
  if (status === 0) return 'network_error'
  if (status === 400) return 'invalid_request'
  if (status === 404) return 'not_found'
  if (status === 409) return 'conflict'
  if (status === 422) return 'invalid_state'
  if (status === 429) return 'rate_limited'
  if (status === 502) return 'upstream_failure'
  if (status === 504) return 'timeout'
  if (status >= 500) return 'server_error'
  return 'request_failed'
}

/** Friendly one-line explanation for banners and toasts. */
export function describeError(error: unknown): string {
  if (error instanceof ApiError) {
    switch (error.code) {
      case 'network_error':
        return 'Could not reach the Trail API. Is the backend running?'
      case 'paper_not_found':
        return 'That paper could not be found.'
      case 'paper_processing':
        return 'This paper is already being processed. Retrying…'
      case 'paper_not_ready':
        return 'This paper is not ready yet. Processing must finish first.'
      case 'invalid_query':
      case 'invalid_request':
        return error.message || 'The request was invalid.'
      case 'arxiv_unavailable':
      case 'upstream_failure':
        return 'The paper source is unavailable right now. Please try again.'
      case 'provider_unavailable':
        return 'The answer service is unavailable right now. Please try again.'
      case 'ingestion_timeout':
        return 'Processing took too long and was stopped. You can retry.'
      case 'rate_limited':
        return 'Rate limited by the paper source. Wait a moment and retry.'
      case 'timeout':
        return 'The request timed out. Please try again.'
      default:
        return error.message || 'Something went wrong.'
    }
  }
  if (error instanceof Error && error.message) return error.message
  return 'Something went wrong.'
}

/** True when the error came from a server response (safe to retry deliberately). */
export function isApiError(error: unknown): error is ApiError {
  return error instanceof ApiError
}
