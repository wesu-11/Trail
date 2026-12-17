import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { ApiError } from '../api/errors'
import { AppRoutes } from '../routes'
import { createFakeApi, renderWithProviders } from '../test/utils'

function fastMock() {
  return createFakeApi({
    latency: { health: 0, discovery: 0, add: 0, library: 0, paper: 0, search: 0, ask: 0 },
  })
}

async function openReadyPaper(client = fastMock(), externalId = '1706.03762') {
  const { paper_id } = await client.addLibraryPaper(externalId)
  renderWithProviders(<AppRoutes />, { api: client, route: `/library/${paper_id}` })
  return { client, paper_id }
}

describe('PaperPage: overview', () => {
  it('shows title, abstract, details and references after processing', async () => {
    await openReadyPaper()

    expect(
      await screen.findByRole('heading', { name: 'Attention Is All You Need' }),
    ).toBeInTheDocument()
    expect(screen.getByText(/Ashish Vaswani/)).toBeInTheDocument()
    expect(screen.getByText('Ready')).toBeInTheDocument()

    // Abstract and details regions are wired through aria-labelledby.
    expect(screen.getByRole('region', { name: 'Abstract' })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Paper details' })).toBeInTheDocument()
    expect(screen.getByText(/the Transformer, based solely on attention/)).toBeInTheDocument()

    // Details (from the backend PaperDetail schema)
    expect(screen.getByText('1706.03762')).toBeInTheDocument()
    expect(screen.getByText('2017-06-12')).toBeInTheDocument()
    expect(screen.getByText('arXiv abs ↗')).toBeInTheDocument()
  })

  it('normalizes author strings and objects on the detail page', async () => {
    const base = fastMock()
    const { paper_id } = await base.addLibraryPaper('1706.03762')
    const api = {
      ...base,
      getPaper: async (id: string) => {
        const paper = await base.getPaper(id)
        return {
          ...paper,
          authors: [
            'Ashish Vaswani',
            { name: 'Noam Shazeer' },
            { given: 'Niki', family: 'Parmar' },
            '  ',
          ],
        }
      },
    }
    renderWithProviders(<AppRoutes />, { api, route: `/library/${paper_id}` })

    expect(
      await screen.findByText('Ashish Vaswani, Noam Shazeer, Niki Parmar'),
    ).toBeInTheDocument()
  })

  it('does not show document extraction warnings anywhere on the paper page', async () => {
    const base = fastMock()
    const { paper_id } = await base.addLibraryPaper('1706.03762')
    const extractionWarnings = [
      'used_pypdf_parser',
      'adaptive_parser_selection',
      'adaptive_parser_comparison',
      'removed_repeated_headers_footers',
      'used_pypdf_parser',
    ]
    const api = {
      ...base,
      getPaper: async (id: string) => {
        const paper = await base.getPaper(id)
        return {
          ...paper,
          document: paper.document
            ? { ...paper.document, warnings: extractionWarnings }
            : null,
        }
      },
    }
    renderWithProviders(<AppRoutes />, { api, route: `/library/${paper_id}` })

    // The paper itself still renders normally...
    expect(
      await screen.findByRole('heading', { name: 'Attention Is All You Need' }),
    ).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Abstract' })).toBeInTheDocument()

    // ...but the yellow Extraction Warnings block (and each warning in it)
    // is gone from the overview/details UI, even though the backend still
    // returns the stored warnings in the payload.
    expect(screen.queryByRole('region', { name: 'Extraction warnings' })).not.toBeInTheDocument()
    expect(screen.queryByText('Extraction warnings')).not.toBeInTheDocument()
    for (const warning of new Set(extractionWarnings)) {
      expect(screen.queryByText(warning)).not.toBeInTheDocument()
    }
  })

  it('keeps genuine processing failures visible alongside (hidden) extraction warnings', async () => {
    const base = fastMock()
    await base.addLibraryPaper('1409.0473') // first run fails → status failed
    const { paper_id } = (await base.listLibrary()).items[0]
    const api = {
      ...base,
      getPaper: async (id: string) => {
        const paper = await base.getPaper(id)
        return {
          ...paper,
          status: 'failed' as const,
          error: 'The PDF could not be processed: invalid PDF.',
          document: {
            document_id: paper.document?.document_id ?? 'doc-failed',
            status: 'failed',
            warnings: ['used_pypdf_parser', 'adaptive_parser_selection'],
          },
        }
      },
    }
    renderWithProviders(<AppRoutes />, { api, route: `/library/${paper_id}` })

    expect(await screen.findByText('Processing failed')).toBeInTheDocument()
    expect(screen.getByText(/invalid PDF/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Retry processing' })).toBeInTheDocument()

    expect(screen.queryByText('Extraction warnings')).not.toBeInTheDocument()
    expect(screen.queryByText('used_pypdf_parser')).not.toBeInTheDocument()
    expect(screen.queryByText('adaptive_parser_selection')).not.toBeInTheDocument()
  })

  it('lists references in the References tab', async () => {
    await openReadyPaper()
    const user = userEvent.setup()

    await user.click(await screen.findByRole('tab', { name: /References/ }))

    expect(await screen.findByText(/Bahdanau, D\./)).toBeInTheDocument()
    expect(screen.getByText(/Sequence to sequence learning with neural networks/)).toBeInTheDocument()
    expect(screen.getByText(/4 references stored/)).toBeInTheDocument()
  })

  it('handles a missing paper with an error banner', async () => {
    const api = {
      ...fastMock(),
      getPaper: () => Promise.reject(new ApiError(404, 'paper_not_found', 'Paper was not found.')),
    }
    renderWithProviders(<AppRoutes />, { api, route: '/library/missing-id' })

    const banner = await screen.findByRole('alert')
    expect(banner).toHaveTextContent('That paper could not be found.')
    expect(screen.getByRole('link', { name: '← Library' })).toBeInTheDocument()
  })
})

describe('PaperPage: delete', () => {
  it('deletes the paper from the detail page after confirmation and returns to the library', async () => {
    const { client } = await openReadyPaper()
    const user = userEvent.setup()

    await user.click(
      await screen.findByRole('button', { name: 'Delete Attention Is All You Need' }),
    )
    expect(screen.getByRole('alertdialog', { name: /Delete Attention Is All You Need/ })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Delete paper' }))

    expect(await screen.findByText('Your library is empty')).toBeInTheDocument()
    expect((await client.listLibrary()).items).toEqual([])
  })
})

describe('PaperPage: in-paper search', () => {
  it('finds passages with score, section and page metadata', async () => {
    await openReadyPaper()
    const user = userEvent.setup()

    await user.click(await screen.findByRole('tab', { name: 'Search' }))
    const box = screen.getByRole('searchbox', { name: 'Search within this paper' })
    await user.type(box, 'BLEU score English German')
    await user.click(screen.getByRole('button', { name: 'Search paper' }))

    expect(await screen.findByText(/passages found/)).toBeInTheDocument()
    expect(screen.getAllByText(/BLEU/).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/score \d\.\d\d/).length).toBeGreaterThan(0)
  })

  it('shows an empty state when no passages match', async () => {
    await openReadyPaper()
    const user = userEvent.setup()

    await user.click(await screen.findByRole('tab', { name: 'Search' }))
    await user.type(
      screen.getByRole('searchbox', { name: 'Search within this paper' }),
      'zzzqqxx',
    )
    await user.click(screen.getByRole('button', { name: 'Search paper' }))

    expect(await screen.findByText('No matching passages')).toBeInTheDocument()
  })

  it('disables search while the paper is not ready', async () => {
    const api = fastMock()
    await api.addLibraryPaper('1409.0473') // first run fails → status failed
    const { paper_id } = (await api.listLibrary()).items[0]
    renderWithProviders(<AppRoutes />, { api, route: `/library/${paper_id}` })

    expect(await screen.findByText('Processing failed')).toBeInTheDocument()
    expect(screen.getByRole('tab', { name: 'Search' })).toHaveAttribute('aria-disabled', 'true')
    expect(screen.getByRole('tab', { name: 'Ask' })).toHaveAttribute('aria-disabled', 'true')
    expect(screen.getByRole('button', { name: 'Retry processing' })).toBeInTheDocument()
  })
})

describe('PaperPage: ask and citations', () => {
  it('answers a question with clickable citations and an evidence panel', async () => {
    await openReadyPaper()
    const user = userEvent.setup()

    await user.click(await screen.findByRole('tab', { name: 'Ask' }))
    await user.type(
      screen.getByLabelText('Ask a question about this paper'),
      'What BLEU score did the model achieve on English-to-German?',
    )
    await user.click(screen.getByRole('button', { name: 'Ask' }))

    const answer = await screen.findByTestId('answer-view')
    expect(within(answer).getByText('Verified answer')).toBeInTheDocument()
    // Focus moves to the finished answer, then to the activated evidence.
    expect(answer).toHaveFocus()
    // Trail's sources are a separate numbered list, not markers parsed from prose.
    await user.click(screen.getByRole('button', { name: 'Go to source 1' }))
    const card = screen.getByTestId('evidence-card-1')
    expect(card.className).toContain('bg-indigo-400')
    expect(card).toHaveTextContent('4 Results')
    expect(card).toHaveTextContent('p. 7')
    expect(card).toHaveTextContent('BLEU')

    // Source metadata from the system, not invented by the model.
    expect(card).toHaveTextContent('Attention Is All You Need')
    expect(screen.getByText('gemini')).toBeInTheDocument()
    expect(screen.getByText('all-MiniLM-L6-v2')).toBeInTheDocument()
  })

  it('shows the insufficient-evidence state with no citations', async () => {
    await openReadyPaper()
    const user = userEvent.setup()

    await user.click(await screen.findByRole('tab', { name: 'Ask' }))
    await user.type(
      screen.getByLabelText('Ask a question about this paper'),
      'What does the table show?',
    )
    await user.click(screen.getByRole('button', { name: 'Ask' }))

    const callout = await screen.findByTestId('insufficient-answer')
    expect(callout).toHaveTextContent('Insufficient evidence')
    expect(callout).toHaveTextContent('could not find enough evidence')
    expect(screen.queryByRole('button', { name: /Go to source/ })).not.toBeInTheDocument()
  })

  it('shows an error banner when the provider fails', async () => {
    const base = fastMock()
    const { paper_id } = await base.addLibraryPaper('1706.03762')
    const api = {
      ...base,
      ask: () => Promise.reject(new ApiError(502, 'provider_unavailable', 'Provider is down.')),
    }
    renderWithProviders(<AppRoutes />, { api, route: `/library/${paper_id}` })
    const user = userEvent.setup()

    await user.click(await screen.findByRole('tab', { name: 'Ask' }))
    await user.type(screen.getByLabelText('Ask a question about this paper'), 'What is the dropout rate?')
    await user.click(screen.getByRole('button', { name: 'Ask' }))

    const banner = await screen.findByRole('alert')
    expect(banner).toHaveTextContent('The answer service is unavailable right now.')
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument()
  })

  it('starts from a suggestion chip in the idle state', async () => {
    await openReadyPaper()
    const user = userEvent.setup()

    await user.click(await screen.findByRole('tab', { name: 'Ask' }))
    expect(screen.getByText('Ask anything about this paper')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Summarize the abstract.' }))
    expect(await screen.findByTestId('answer-view')).toBeInTheDocument()
  })
})

describe('PaperPage: tab accessibility', () => {
  it('links tabs to panels and supports arrow-key navigation', async () => {
    await openReadyPaper()
    const user = userEvent.setup()

    const overview = await screen.findByRole('tab', { name: 'Overview' })
    expect(overview).toHaveAttribute('aria-controls', 'panel-overview')
    expect(overview).toHaveAttribute('tabindex', '0')
    overview.focus()

    await user.keyboard('{ArrowRight}')
    const references = screen.getByRole('tab', { name: /References/ })
    expect(references).toHaveFocus()
    expect(references).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByRole('tabpanel', { name: /References/ })).toBeVisible()
    const overviewPanel = document.getElementById('panel-overview')
    expect(overviewPanel).toHaveAttribute('aria-labelledby', 'tab-overview')
    expect(overviewPanel).not.toBeVisible()

    await user.keyboard('{Home}')
    expect(overview).toHaveFocus()
  })
})
