import type { IngestionJobStatus, PaperStatus } from '../api/types'

/** Shared ingestion polling cadence for list/detail views. */
export const INGESTION_POLL_INTERVAL_MS = 1500
/** Maximum backoff interval for ingestion polling (after many retries). */
export const MAX_INGESTION_POLL_INTERVAL_MS = 30_000

/**
 * The slice of React Query's query object the backoff reads.  In v5 the
 * consecutive-update counter lives at ``state.dataUpdateCount`` (there is no
 * ``refetchCount`` field).
 */
export interface RefetchQueryLike {
  state?: { dataUpdateCount?: number }
}

/**
 * Poll only while a paper can still change state; terminal states stop the
 * interval.  Used as React Query's `refetchInterval` callback so queued and
 * processing papers update without endless polling once they settle.
 *
 * Backoff: the interval doubles with each consecutive data update, up to
 * MAX_INGESTION_POLL_INTERVAL_MS.  This bounds API load when papers take a
 * long time to process while still responding promptly at first.  A number is
 * always returned while a paper is active -- returning ``undefined`` would
 * disable polling.
 */
export function ingestionRefetchInterval(
  status: PaperStatus | IngestionJobStatus | undefined,
  query?: RefetchQueryLike,
): number | false {
  if (status !== 'queued' && status !== 'processing') return false
  const updates = Math.max(0, query?.state?.dataUpdateCount ?? 0)
  return Math.min(
    INGESTION_POLL_INTERVAL_MS * 2 ** Math.min(updates, 5),
    MAX_INGESTION_POLL_INTERVAL_MS,
  )
}
