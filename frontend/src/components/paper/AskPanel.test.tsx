import { act, fireEvent, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import type { AskResponse } from '../../api/types'
import { createFakeApi, renderWithProviders } from '../../test/utils'
import { AskPanel } from './AskPanel'

const FAST = { health: 0, discovery: 0, add: 0, library: 0, paper: 0, search: 0, ask: 0 }

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((res) => {
    resolve = res
  })
  return { promise, resolve }
}

function answer(text: string): AskResponse {
  return {
    answer_id: `a-${text}`,
    answer: text,
    insufficient_evidence: false,
    verification_status: 'verified',
    paper_id: 'p1',
    title: 'Paper',
    citations: [],
    warnings: [],
  }
}

function setup() {
  return createFakeApi({ latency: FAST })
}

describe('AskPanel request lifecycle', () => {
  it('aborts the superseded question and ignores its late response', async () => {
    const first = deferred<AskResponse>()
    const second = deferred<AskResponse>()
    const signals: AbortSignal[] = []
    const api = {
      ...setup(),
      ask: (_request: unknown, signal?: AbortSignal) => {
        signals.push(signal as AbortSignal)
        return signals.length === 1 ? first.promise : second.promise
      },
    }
    renderWithProviders(<AskPanel paperId="p1" />, { api })
    const user = userEvent.setup()
    const input = screen.getByLabelText('Ask a question about this paper')
    const form = input.closest('form') as HTMLFormElement

    await user.type(input, 'first question')
    fireEvent.submit(form)
    expect(await screen.findByText(/Retrieving passages/)).toBeInTheDocument()

    await user.clear(input)
    await user.type(input, 'second question')
    fireEvent.submit(form)
    expect(signals).toHaveLength(2)
    expect(signals[0]?.aborted).toBe(true)

    await act(async () => second.resolve(answer('SECOND ANSWER')))
    expect(await screen.findByText('SECOND ANSWER')).toBeInTheDocument()

    await act(async () => first.resolve(answer('FIRST ANSWER')))
    expect(screen.queryByText('FIRST ANSWER')).not.toBeInTheDocument()
  })

  it('does not issue duplicate answers for a repeated in-flight question', async () => {
    let calls = 0
    const pending = deferred<AskResponse>()
    const api = {
      ...setup(),
      ask: () => {
        calls += 1
        return pending.promise
      },
    }
    renderWithProviders(<AskPanel paperId="p1" />, { api })
    const user = userEvent.setup()
    const input = screen.getByLabelText('Ask a question about this paper')
    const form = input.closest('form') as HTMLFormElement

    await user.type(input, 'What dropout rate?')
    fireEvent.submit(form)
    fireEvent.submit(form)

    expect(calls).toBe(1)
  })
})
