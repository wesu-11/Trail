import { describe, expect, it } from 'vitest'
import { INGESTION_POLL_INTERVAL_MS, MAX_INGESTION_POLL_INTERVAL_MS, ingestionRefetchInterval } from './polling'

describe('ingestionRefetchInterval', () => {
  it('polls while a paper is queued or processing', () => {
    expect(ingestionRefetchInterval('queued')).toBe(INGESTION_POLL_INTERVAL_MS)
    expect(ingestionRefetchInterval('processing')).toBe(INGESTION_POLL_INTERVAL_MS)
  })

  it('stops at terminal or unknown states', () => {
    expect(ingestionRefetchInterval('ready')).toBe(false)
    expect(ingestionRefetchInterval('failed')).toBe(false)
    expect(ingestionRefetchInterval(undefined)).toBe(false)
  })

  it('applies backoff: interval doubles with each consecutive refetch, capped at MAX', () => {
    // First poll: base interval
    expect(ingestionRefetchInterval('queued', { state: { refetchCount: 0 } })).toBe(
      INGESTION_POLL_INTERVAL_MS,
    )
    // Second poll: doubled
    expect(ingestionRefetchInterval('queued', { state: { refetchCount: 1 } })).toBe(
      INGESTION_POLL_INTERVAL_MS * 2,
    )
    // Third poll: doubled again, but capped at MAX
    expect(ingestionRefetchInterval('queued', { state: { refetchCount: 5 } })).toBe(
      MAX_INGESTION_POLL_INTERVAL_MS,
    )
    // Very high count, still capped
    expect(ingestionRefetchInterval('queued', { state: { refetchCount: 10 } })).toBe(
      MAX_INGESTION_POLL_INTERVAL_MS,
    )
  })

  it('returns false for terminal states regardless of refetchCount', () => {
    expect(ingestionRefetchInterval('ready', { state: { refetchCount: 0 } })).toBe(false)
    expect(ingestionRefetchInterval('failed', { state: { refetchCount: 0 } })).toBe(false)
    expect(ingestionRefetchInterval('succeeded', { state: { refetchCount: 0 } })).toBe(false)
    expect(ingestionRefetchInterval('cancelled', { state: { refetchCount: 0 } })).toBe(false)
  })
})
