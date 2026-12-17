import { describe, expect, it } from 'vitest'
import { addLibraryPaperWithRetry, waitForIngestion } from './addPaper'
import { ApiError } from './errors'
import type { AddPaperResponse } from './types'
import type { IngestionJobInfo } from './types'

const ready: AddPaperResponse = { paper_id: 'p1', status: 'ready', chunk_count: 3, references_count: 1 }
const succeededJob: IngestionJobInfo = {
  job_id: 'j1', paper_id: 'p1', status: 'succeeded', attempts: 1, max_attempts: 3, force: false,
}

describe('addLibraryPaperWithRetry', () => {
  it('polls an accepted job until it succeeds', async () => {
    let polls = 0
    const result = await waitForIngestion(
      {
        getIngestionJob: async () => {
          polls++
          return {
            ...succeededJob,
            status: polls === 1 ? 'running' : 'succeeded',
            processing_time_ms: 125,
          }
        },
      },
      { paper_id: 'p1', job_id: 'j1', status: 'queued' },
      { delayMs: 0 },
    )
    expect(result).toMatchObject({ status: 'ready', processing_time_ms: 125 })
    expect(polls).toBe(2)
  })

  it('returns a useful failed result from the terminal job error', async () => {
    const result = await waitForIngestion(
      {
        getIngestionJob: async () => ({
          ...succeededJob,
          status: 'failed',
          last_error: 'extraction_failed: Empty PDF',
        }),
      },
      { paper_id: 'p1', job_id: 'j1', status: 'processing' },
      { delayMs: 0 },
    )
    expect(result).toMatchObject({ status: 'failed', error: 'extraction_failed: Empty PDF' })
  })

  it('returns the first successful response without retrying', async () => {
    let calls = 0
    const api = {
      addLibraryPaper: async () => {
        calls++
        return ready
      },
      getIngestionJob: async () => succeededJob,
    }

    const result = await addLibraryPaperWithRetry(api, '1706.03762', { delayMs: 0 })

    expect(result).toEqual(ready)
    expect(calls).toBe(1)
  })

  it('retries after 409 paper_processing until the paper settles', async () => {
    let calls = 0
    const api = {
      addLibraryPaper: async (): Promise<AddPaperResponse> => {
        calls++
        if (calls < 3) {
          throw new ApiError(409, 'paper_processing', 'processing', { status: 'processing' })
        }
        return ready
      },
      getIngestionJob: async () => succeededJob,
    }

    const conflicts: number[] = []
    const result = await addLibraryPaperWithRetry(api, '1706.03762', {
      delayMs: 0,
      attempts: 4,
      onProcessingConflict: () => conflicts.push(calls),
    })

    expect(result.status).toBe('ready')
    expect(calls).toBe(3)
    expect(conflicts).toEqual([1, 2])
  })

  it('does not retry non-conflict errors', async () => {
    let calls = 0
    const api = {
      addLibraryPaper: async (): Promise<AddPaperResponse> => {
        calls++
        throw new ApiError(502, 'arxiv_unavailable', 'arXiv is down')
      },
      getIngestionJob: async () => succeededJob,
    }

    await expect(addLibraryPaperWithRetry(api, 'x', { delayMs: 0 })).rejects.toMatchObject({
      code: 'arxiv_unavailable',
    })
    expect(calls).toBe(1)
  })

  it('throws paper_processing after exhausting attempts', async () => {
    let calls = 0
    const api = {
      addLibraryPaper: async (): Promise<AddPaperResponse> => {
        calls++
        throw new ApiError(409, 'paper_processing', 'processing')
      },
      getIngestionJob: async () => succeededJob,
    }

    await expect(
      addLibraryPaperWithRetry(api, 'x', { delayMs: 0, attempts: 2 }),
    ).rejects.toMatchObject({ code: 'paper_processing' })
    expect(calls).toBe(2)
  })
})
