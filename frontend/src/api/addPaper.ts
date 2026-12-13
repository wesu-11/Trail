import type { TrailApi } from './client'
import { ApiError } from './errors'
import type { AddPaperResponse } from './types'

export interface AddRetryOptions {
  /** Total attempts including the first. Default 4. */
  attempts?: number
  /** Delay between attempts after a 409 `paper_processing`. Default 1500 ms. */
  delayMs?: number
  /** Called after each 409 so the UI can show "still processing…". */
  onProcessingConflict?: () => void
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

/**
 * Add a paper with the retry the contract asks for: the backend returns a
 * quick 409 `paper_processing` when an ingest is already running (the
 * recommended behavior), and the client retries until it settles.
 *
 * Other errors are thrown immediately — they need a human decision (retry
 * button), not a blind loop.
 */
export async function addLibraryPaperWithRetry(
  api: Pick<TrailApi, 'addLibraryPaper'>,
  externalId: string,
  options: AddRetryOptions = {},
): Promise<AddPaperResponse> {
  const attempts = options.attempts ?? 4
  const delayMs = options.delayMs ?? 1500

  for (let attempt = 0; attempt < attempts; attempt++) {
    try {
      return await api.addLibraryPaper(externalId)
    } catch (error) {
      const isLast = attempt === attempts - 1
      if (error instanceof ApiError && error.code === 'paper_processing' && !isLast) {
        options.onProcessingConflict?.()
        await sleep(delayMs)
        continue
      }
      throw error
    }
  }
  throw new ApiError(409, 'paper_processing', 'This paper is still being processed.')
}
