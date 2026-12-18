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

/** A promise whose settlement the test controls explicitly, with no timers. */
function createDeferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

async function searchFor(query: string) {
  const user = userEvent.setup()
  await user.type(screen.getByRole('searchbox', { name: 'Search arXiv' }), query)
  await user.click(screen.getByRole('button', { name: 'Search' }))
}

describe('DiscoverPage', () => {
  it('shows the idle hero and suggestion chips before searching', () => {
    renderWithProviders(<AppRoutes />, { api: fastMock() })

    expect(
      screen.getByRole('heading', { name: 'Discover research papers' }),
    ).toBeInTheDocument()
    expect(screen.getByRole('searchbox', { name: 'Search arXiv' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'attention' })).toBeInTheDocument()
  })

  it('searches arXiv and renders result cards', async () => {
    renderWithProviders(<AppRoutes />, { api: fastMock() })
    await searchFor('attention')

    expect(await screen.findByText('Attention Is All You Need')).toBeInTheDocument()
    expect(screen.getByText(/Ashish Vaswani/)).toBeInTheDocument()
    expect(screen.getByText(/arXiv:1706.03762/)).toBeInTheDocument()
    expect(screen.getByText(/\d+ results? for/)).toBeInTheDocument()
  })

  it('shows an empty state when nothing matches', async () => {
    renderWithProviders(<AppRoutes />, { api: fastMock() })
    await searchFor('zzzqqxx')

    expect(await screen.findByText(/No papers found for/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Clear search' })).toBeInTheDocument()
  })

  it('shows an error banner with retry when discovery fails', async () => {
    const api = {
      ...fastMock(),
      discovery: () =>
        Promise.reject(new ApiError(502, 'arxiv_unavailable', 'arXiv is unavailable.')),
    }
    renderWithProviders(<AppRoutes />, { api })

    await searchFor('attention')

    const banner = await screen.findByRole('alert')
    expect(banner).toHaveTextContent('The paper source is unavailable right now.')
    expect(banner).toHaveTextContent('arxiv_unavailable · HTTP 502')
    expect(within(banner).getByRole('button', { name: 'Retry' })).toBeInTheDocument()
  })

  it('adds a paper to the library with a loading state, then shows success', async () => {
    const baseApi = fastMock()
    // Gate ingestion on a deferred promise: it cannot settle until the test
    // resolves it, so the processing state is observable deterministically
    // instead of racing the zero-latency mock. Once released, the real mock
    // add runs, preserving its library state and chunk counts.
    const ingestion = createDeferred<void>()
    const api = {
      ...baseApi,
      addLibraryPaper: async (externalId: string) => {
        await ingestion.promise
        return baseApi.addLibraryPaper(externalId)
      },
    }
    renderWithProviders(<AppRoutes />, { api })

    await searchFor('attention')
    const user = userEvent.setup()
    const card = (await screen.findByText('Attention Is All You Need')).closest(
      'article',
    ) as HTMLElement
    const addBtn = within(card).getByRole('button', { name: 'Add to library' })

    await user.click(addBtn)

    // While ingestion is pending, the card shows the processing state and
    // has not yet settled into the ready state.
    expect(await screen.findByText(/Processing…/)).toBeInTheDocument()
    expect(screen.queryByText(/In library · 7 chunks/)).not.toBeInTheDocument()

    ingestion.resolve(undefined)

    // …then the settled ready state with counts and a link into the library.
    expect(await screen.findByText(/In library · 7 chunks/)).toBeInTheDocument()
    const openLink = await screen.findByRole('link', { name: 'Open paper →' })
    expect(openLink).toHaveAttribute('href', expect.stringContaining('/library/'))

    // The library query was invalidated; the paper really exists.
    const library = await api.listLibrary()
    expect(library.items).toHaveLength(1)
    expect(library.items[0].status).toBe('ready')
  })

  it('shows a failed state with retry for a paper that fails extraction', async () => {
    const api = fastMock()
    renderWithProviders(<AppRoutes />, { api })

    await searchFor('Sequence to Sequence')
    const user = userEvent.setup()
    const card = (await screen.findByText(/Sequence to Sequence Learning/)).closest(
      'article',
    ) as HTMLElement

    await user.click(within(card).getByRole('button', { name: 'Add to library' }))
    expect(await screen.findByText(/Processing failed/)).toBeInTheDocument()
    expect(screen.getByText(/No extractable text found in PDF/)).toBeInTheDocument()

    // Retry reprocesses and succeeds (idempotent by design).
    await user.click(within(card).getByRole('button', { name: 'Retry processing' }))
    expect(await screen.findByText(/In library/)).toBeInTheDocument()
  })

  it('keeps each result card independent when adding multiple papers', async () => {
    const api = fastMock()
    renderWithProviders(<AppRoutes />, { api })

    await searchFor('neural')
    const user = userEvent.setup()

    const attentionCard = (await screen.findByText('Attention Is All You Need')).closest(
      'article',
    ) as HTMLElement
    await user.click(within(attentionCard).getByRole('button', { name: 'Add to library' }))
    expect(await within(attentionCard).findByText(/In library/)).toBeInTheDocument()

    // Other cards still offer the add action.
    const resnetCard = screen
      .getByText(/Deep Residual Learning/)
      .closest('article') as HTMLElement
    expect(within(resnetCard).getByRole('button', { name: 'Add to library' })).toBeInTheDocument()
  })


  it('retries a failed ingestion through the retry endpoint', async () => {
    const base = fastMock()
    const retried: string[] = []
    const api = {
      ...base,
      retryLibraryPaper: async (paperId: string) => {
        retried.push(paperId)
        return base.retryLibraryPaper(paperId)
      },
    }
    renderWithProviders(<AppRoutes />, { api })

    await searchFor('Sequence to Sequence')
    const user = userEvent.setup()
    const card = (await screen.findByText(/Sequence to Sequence Learning/)).closest(
      'article',
    ) as HTMLElement
    await user.click(within(card).getByRole('button', { name: 'Add to library' }))
    expect(await screen.findByText(/Processing failed/)).toBeInTheDocument()

    await user.click(within(card).getByRole('button', { name: 'Retry processing' }))
    expect(await screen.findByText(/In library/)).toBeInTheDocument()
    expect(retried).toHaveLength(1)
  })

  it('does not submit an empty query', async () => {
    renderWithProviders(<AppRoutes />, { api: fastMock() })
    expect(screen.getByRole('button', { name: 'Search' })).toBeDisabled()
  })
})
