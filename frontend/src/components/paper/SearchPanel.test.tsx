import { act, fireEvent, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import type { SearchResponse } from '../../api/types'
import { createFakeApi, renderWithProviders } from '../../test/utils'
import { SearchPanel } from './SearchPanel'

const FAST = { health: 0, discovery: 0, add: 0, library: 0, paper: 0, search: 0, ask: 0 }

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((res) => {
    resolve = res
  })
  return { promise, resolve }
}

function response(text: string): SearchResponse {
  return {
    query: 'q',
    results: [
      { chunk_id: `c-${text}`, paper_id: 'p1', title: 'Paper', score: 0.9, text },
    ],
  }
}

function setup() {
  return createFakeApi({ latency: FAST })
}

describe('SearchPanel request lifecycle', () => {
  it('aborts the superseded request and never lets its late response win', async () => {
    const first = deferred<SearchResponse>()
    const second = deferred<SearchResponse>()
    const signals: AbortSignal[] = []
    const api = {
      ...setup(),
      searchPaper: (_request: unknown, signal?: AbortSignal) => {
        signals.push(signal as AbortSignal)
        return signals.length === 1 ? first.promise : second.promise
      },
    }
    renderWithProviders(<SearchPanel paperId="p1" />, { api })
    const user = userEvent.setup()
    const input = screen.getByRole('searchbox')
    const form = input.closest('form') as HTMLFormElement

    await user.type(input, 'first')
    fireEvent.submit(form)
    expect(await screen.findByText(/Searching…/)).toBeInTheDocument()

    await user.clear(input)
    await user.type(input, 'second')
    fireEvent.submit(form)
    expect(signals).toHaveLength(2)
    expect(signals[0]?.aborted).toBe(true)

    await act(async () => second.resolve(response('SECOND RESULT')))
    expect(await screen.findByText('SECOND RESULT')).toBeInTheDocument()

    // The transport ignored the abort and resolved late: the stale guard
    // still prevents it from overwriting the newer result.
    await act(async () => first.resolve(response('FIRST RESULT')))
    expect(screen.queryByText('FIRST RESULT')).not.toBeInTheDocument()
  })

  it('ignores a duplicate submission of the in-flight query', async () => {
    let calls = 0
    const pending = deferred<SearchResponse>()
    const api = {
      ...setup(),
      searchPaper: () => {
        calls += 1
        return pending.promise
      },
    }
    renderWithProviders(<SearchPanel paperId="p1" />, { api })
    const user = userEvent.setup()
    const input = screen.getByRole('searchbox')
    const form = input.closest('form') as HTMLFormElement

    await user.type(input, 'dropout')
    fireEvent.submit(form)
    fireEvent.submit(form)

    expect(calls).toBe(1)
  })

  it('aborts the in-flight request when the panel unmounts', async () => {
    let signal: AbortSignal | undefined
    const api = {
      ...setup(),
      searchPaper: (_request: unknown, received?: AbortSignal) => {
        signal = received
        return new Promise<SearchResponse>(() => undefined)
      },
    }
    const { unmount } = renderWithProviders(<SearchPanel paperId="p1" />, { api })
    const user = userEvent.setup()
    const input = screen.getByRole('searchbox')

    await user.type(input, 'dropout')
    fireEvent.submit(input.closest('form') as HTMLFormElement)
    expect(signal?.aborted).toBe(false)

    unmount()
    expect(signal?.aborted).toBe(true)
  })
})
