import type { TrailApi } from './client'
import { ApiError } from './errors'
import type { AddPaperResponse, IngestionJobInfo } from './types'

export interface AddRetryOptions {
  /** Total attempts including the first. Default 4. */
  attempts?: number
  /** Delay between attempts after a 409 `paper_processing`. Default 1500 ms. */
  delayMs?: number
  /** Called after each 409 so the UI can show "still processing…". */
  onProcessingConflict?: () => void
  signal?: AbortSignal
}

const TERMINAL = new Set<IngestionJobInfo['status']>(['succeeded', 'failed', 'cancelled'])

/** Wait for the durable job accepted by POST /library/papers to settle. */
export async function waitForIngestion(
  api: Pick<TrailApi, 'getIngestionJob'>,
  accepted: AddPaperResponse,
  options: {
    delayMs?: number
    onUpdate?: (job: IngestionJobInfo) => void
    signal?: AbortSignal
  } = {},
): Promise<AddPaperResponse> {
  if (!accepted.job_id || accepted.status === 'ready' || accepted.status === 'failed') return accepted
  const delayMs = options.delayMs ?? 1000
  while (true) {
    await sleep(delayMs, options.signal)
    const job = await api.getIngestionJob(accepted.job_id, options.signal)
    options.onUpdate?.(job)
    if (!TERMINAL.has(job.status)) continue
    if (job.status === 'succeeded') {
      return { ...accepted, status: 'ready', processing_time_ms: job.processing_time_ms }
    }
    return { ...accepted, status: 'failed', error: job.last_error ?? 'Ingestion did not complete.' }
  }
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'))
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timeout)
      signal?.removeEventListener('abort', onAbort)
      reject(new DOMException('Aborted', 'AbortError'))
    }
    const timeout = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

/**
 * Add a paper and wait for its asynchronously accepted job to settle.
 *
 * Other errors are thrown immediately — they need a human decision (retry
 * button), not a blind loop.
 */
export async function addLibraryPaperWithRetry(
  api: Pick<TrailApi, 'addLibraryPaper' | 'getIngestionJob'>,
  externalId: string,
  options: AddRetryOptions = {},
): Promise<AddPaperResponse> {
  const attempts = options.attempts ?? 4
  const delayMs = options.delayMs ?? 1500

  for (let attempt = 0; attempt < attempts; attempt++) {
    try {
      const accepted = await api.addLibraryPaper(externalId, options.signal)
      return await waitForIngestion(api, accepted, { signal: options.signal })
    } catch (error) {
      const isLast = attempt === attempts - 1
      if (error instanceof ApiError && error.code === 'paper_processing' && !isLast) {
        options.onProcessingConflict?.()
        await sleep(delayMs, options.signal)
        continue
      }
      throw error
    }
  }
  throw new ApiError(409, 'paper_processing', 'This paper is still being processed.')
}
