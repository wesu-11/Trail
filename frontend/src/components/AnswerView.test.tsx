import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import type { AskResponse } from '../api/types'
import { AnswerView } from './AnswerView'

const verifiedAnswer: AskResponse = {
  answer_id: 'a1',
  answer: 'The model used a 0.5 dropout rate [1]. Training ran for 100 epochs [2].',
  insufficient_evidence: false,
  verification_status: 'verified',
  paper_id: 'p1',
  title: 'Example paper',
  citations: [
    {
      chunk_id: 'c1',
      paper_id: 'p1',
      title: 'Example paper',
      section_path: '3 Method',
      page_start: 4,
      page_end: 4,
      quote: 'We use a dropout rate of 0.5 throughout training.',
      support_status: 'verified',
    },
    {
      chunk_id: 'c2',
      paper_id: 'p1',
      title: 'Example paper',
      section_path: '4 Results',
      page_start: null,
      page_end: null,
      quote: 'All models were trained for 100 epochs.',
      support_status: 'verified',
    },
  ],
  warnings: [],
  provider: 'gemini',
  model: 'gemini-mock-001',
  prompt_version: 'v1',
  embedding_model: 'all-MiniLM-L6-v2',
  index_version: 'minilm-v1',
  chunking_version: 'v1',
  latency_ms: 1234,
}

function renderAnswer(response: AskResponse, paperUrl?: string) {
  return render(<AnswerView response={response} paperUrl={paperUrl} />)
}

describe('AnswerView', () => {
  it('renders a verified answer with a numbered source list', async () => {
    const user = userEvent.setup()
    renderAnswer(verifiedAnswer)

    expect(screen.getByText('Verified answer')).toBeInTheDocument()
    expect(screen.getByTestId('answer-text')).toHaveTextContent('0.5 dropout rate')

    const marker = screen.getByRole('button', { name: 'Go to source 1' })
    const scrollSpy = vi.spyOn(Element.prototype, 'scrollIntoView')
    await user.click(marker)

    const card = screen.getByTestId('evidence-card-1')
    expect(card.className).toContain('bg-indigo-400')
    expect(scrollSpy).toHaveBeenCalled()
    // Keyboard/screen-reader focus follows the viewport to the evidence.
    expect(card).toHaveFocus()
    scrollSpy.mockRestore()
  })

  it('shows source information for every citation', () => {
    renderAnswer(verifiedAnswer)

    expect(screen.getByTestId('evidence-card-1')).toHaveTextContent(
      'We use a dropout rate of 0.5 throughout training.',
    )
    expect(screen.getByTestId('evidence-card-1')).toHaveTextContent('3 Method')
    expect(screen.getByTestId('evidence-card-1')).toHaveTextContent('p. 4')
    expect(screen.getByTestId('evidence-card-2')).toHaveTextContent('4 Results')
    expect(screen.getByTestId('evidence-card-2')).toHaveTextContent('Page unavailable')
    expect(screen.getAllByText('verified')).toHaveLength(2)
  })

  it('links evidence back to the arXiv paper when a URL is available', () => {
    renderAnswer(verifiedAnswer, 'https://arxiv.org/abs/2401.00001')
    const links = screen.getAllByRole('link', { name: 'arXiv ↗' })
    expect(links).toHaveLength(2)
    expect(links[0]).toHaveAttribute('href', 'https://arxiv.org/abs/2401.00001')
  })

  it('shows run metadata for debugging', () => {
    renderAnswer(verifiedAnswer)
    expect(screen.getByText('Run details')).toBeInTheDocument()
    expect(screen.getByText('gemini-mock-001')).toBeInTheDocument()
    expect(screen.getByText('all-MiniLM-L6-v2')).toBeInTheDocument()
  })

  it('renders an insufficient-evidence callout with no citations', () => {
    renderAnswer({
      ...verifiedAnswer,
      answer: 'Trail could not find enough evidence in this paper to answer that question.',
      insufficient_evidence: true,
      verification_status: 'insufficient',
      citations: [],
    })

    expect(screen.getByTestId('insufficient-answer')).toBeInTheDocument()
    expect(screen.queryByTestId('answer-view')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Show source/ })).not.toBeInTheDocument()
  })

  it('shows warnings and a partial badge for partial answers', () => {
    renderAnswer({
      ...verifiedAnswer,
      verification_status: 'partial',
      answer: 'Only one claim survived verification [1].',
      citations: verifiedAnswer.citations.slice(0, 1),
      warnings: ['Some claims could not be verified against the retrieved passages and were dropped.'],
    })

    expect(screen.getByText('Partial — verified evidence only')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('could not be verified')
    expect(screen.queryByTestId('evidence-card-2')).not.toBeInTheDocument()
  })

  it('never turns ordinary academic [n] references in the prose into Trail citations', () => {
    renderAnswer({
      ...verifiedAnswer,
      answer: 'Prior work [1] and [2] studied this; see also [9]. Our method differs [3].',
    })

    // Bracketed references stay verbatim plain text, no marker buttons in the prose…
    expect(screen.getByTestId('answer-text')).toHaveTextContent('[1] and [2]')
    expect(screen.getByTestId('answer-text')).toHaveTextContent('[9]')
    expect(screen.queryByRole('button', { name: /Show source/ })).not.toBeInTheDocument()
    // …while Trail's own sources live only in the separate numbered list.
    expect(screen.getByRole('navigation', { name: 'Citation sources' })).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: /Go to source/ })).toHaveLength(2)
  })

  it('renders a failed-verification badge when status is failed', () => {
    renderAnswer({
      ...verifiedAnswer,
      verification_status: 'failed',
      answer: 'The answer could not be verified.',
      citations: [],
    })
    expect(screen.getByText('Verification failed')).toBeInTheDocument()
  })
})

describe('AnswerView completeness', () => {
  it('renders a long answer in full without clamping or truncation', () => {
    const longAnswer =
      'Opening sentence. ' + 'A detailed finding with numbers 0.5 and 100 epochs. '.repeat(1500) + 'FINAL-MARKER.'
    renderAnswer({ ...verifiedAnswer, answer: longAnswer })

    const element = screen.getByTestId('answer-text')
    expect(element.textContent).toBe(longAnswer)
    expect(element).toHaveTextContent('FINAL-MARKER.')
  })

  it('renders every verified citation even when two claims cite the same chunk', () => {
    const first = verifiedAnswer.citations[0]
    renderAnswer({
      ...verifiedAnswer,
      citations: [
        first,
        { ...first, quote: 'A second verified quote from the same chunk.' },
      ],
    })

    expect(screen.getAllByTestId(/^evidence-card-/)).toHaveLength(2)
    expect(screen.getAllByRole('button', { name: /Go to source/ })).toHaveLength(2)
    expect(screen.getByText(/A second verified quote from the same chunk\./)).toBeInTheDocument()
  })

  it('shows repair warnings in the insufficient-evidence view', () => {
    renderAnswer({
      ...verifiedAnswer,
      answer: 'Not enough evidence.',
      insufficient_evidence: true,
      verification_status: 'insufficient',
      citations: [],
      warnings: ['repair_failed:provider_error'],
    })

    expect(screen.getByRole('status')).toHaveTextContent('repair attempt failed')
  })

  it('formats repair and claim-rejection warnings for partial answers', () => {
    renderAnswer({
      ...verifiedAnswer,
      verification_status: 'partial',
      warnings: ['repair_outcome:partial', 'claim_dropped:quote_not_found'],
    })

    const status = screen.getByRole('status')
    expect(status).toHaveTextContent('recovered some evidence')
    expect(status).toHaveTextContent('A claim was rejected during verification')
  })
})
