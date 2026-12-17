import type { PaperStatus } from '../api/types'

/** Shared ingestion polling cadence for list/detail views. */
export const INGESTION_POLL_INTERVAL_MS = 1500
/** Maximum backoff interval for ingestion polling (after many retries). */
export const MAX_INGESTION_POLL_INTERVAL_MS = 30_000

/**
 * Poll only while a paper can still change state; terminal states stop the
 * interval.  Used as React Query's `refetchInterval` callback so queued and
 * processing papers update without endless polling once they settle.
 *
 * Backoff: the interval doubles after each consecutive refetch, up to
 * MAX_INGESTION_POLL_INTERVAL_MS.  This bounds API load when papers take
 * a long time to process while still responding promptly at first.
 */
export function ingestionRefetchInterval(
  status: PaperStatus | undefined,
  _query?,
): number | false {
  if (status !== 'queued' && status !== 'processing') return false
  // _query is unused for the simple no-arg case (LibraryPage uses its own
  // inline logic); the two-arg form receives the query object from React Query.
  const base = INGESTION_POLL_INTERVAL_MS
  // Accessor for refetch count across React Query versions.
  const refetchCount =
    (_query?.state?.refetchCount ?? 0)
  const backoff = Math.min(base * 2 ** refetchCount, MAX_INGESTION_POLL_INTERVAL_MS)
  return backoff
}
