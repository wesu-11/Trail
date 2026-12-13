import { describe, expect, it } from 'vitest'
import { addLibraryPaperWithRetry } from './addPaper'
import { ApiError } from './errors'
import type { AddPaperResponse } from './types'

const ready: AddPaperResponse = { paper_id: 'p1', status: 'ready', chunk_count: 3, references_count: 1 }

describe('addLibraryPaperWithRetry', () => {
  it('returns the first successful response without retrying', async () => {
    let calls = 0
    const api = {
      addLibraryPaper: async () => {
        calls++
        return ready
      },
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
    }

    await expect(
      addLibraryPaperWithRetry(api, 'x', { delayMs: 0, attempts: 2 }),
    ).rejects.toMatchObject({ code: 'paper_processing' })
    expect(calls).toBe(2)
  })
})
