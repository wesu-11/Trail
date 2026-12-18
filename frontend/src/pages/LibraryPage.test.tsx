import { screen, waitFor } from '@testing-library/react'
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

describe('LibraryPage', () => {
  it('shows an empty state with a link to discovery', async () => {
    renderWithProviders(<AppRoutes />, { api: fastMock(), route: '/library' })

    expect(await screen.findByText('Your library is empty')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Discover papers' })).toHaveAttribute('href', '/')
  })

  it('lists added papers with status, counts and a link to the detail page', async () => {
    const api = fastMock()
    const { paper_id } = await api.addLibraryPaper('1706.03762')

    renderWithProviders(<AppRoutes />, { api, route: '/library' })

    const link = await screen.findByRole('link', { name: /Attention Is All You Need/ })
    expect(link).toHaveAttribute('href', `/library/${paper_id}`)
    expect(screen.getByText('Ready')).toBeInTheDocument()
    expect(screen.getByText('7 chunks')).toBeInTheDocument()
    expect(screen.getByText('4 references')).toBeInTheDocument()
  })

  it('shows failed papers with a retry hint', async () => {
    const api = fastMock()
    await api.addLibraryPaper('1409.0473') // fails first processing run

    renderWithProviders(<AppRoutes />, { api, route: '/library' })

    expect(await screen.findByText('Failed')).toBeInTheDocument()
    expect(screen.getByText(/Processing failed — open to retry/)).toBeInTheDocument()
  })

  it('shows an error banner when the library request fails', async () => {
    const api = {
      ...fastMock(),
      listLibrary: () => Promise.reject(new ApiError(500, 'server_error', 'Database is down.')),
    }
    renderWithProviders(<AppRoutes />, { api, route: '/library' })

    const banner = await screen.findByRole('alert')
    expect(banner).toHaveTextContent('Database is down.')
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument()
  })


  it('cancels the library request when the page unmounts', async () => {
    const base = fastMock()
    let signal: AbortSignal | undefined
    const api = {
      ...base,
      listLibrary: (
        _params?: { limit?: number; offset?: number },
        received?: AbortSignal,
      ) => {
        signal = received
        return new Promise<never>(() => undefined)
      },
    }
    const { unmount } = renderWithProviders(<AppRoutes />, { api, route: '/library' })

    await waitFor(() => expect(signal).toBeDefined())
    expect(signal?.aborted).toBe(false)

    unmount()
    expect(signal?.aborted).toBe(true)
  })

  it('navigates to the paper detail page from the list', async () => {
    const api = fastMock()
    await api.addLibraryPaper('1512.03385')
    const user = userEvent.setup()

    renderWithProviders(<AppRoutes />, { api, route: '/library' })

    await user.click(await screen.findByRole('link', { name: /Deep Residual Learning/ }))
    expect(await screen.findByRole('heading', { name: /Deep Residual Learning for Image Recognition/ })).toBeInTheDocument()
  })

  it('asks for confirmation before deleting a paper and updates the list', async () => {
    const api = fastMock()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    const user = userEvent.setup()

    renderWithProviders(<AppRoutes />, { api, route: '/library' })

    await user.click(
      await screen.findByRole('button', { name: 'Delete Attention Is All You Need' }),
    )
    // Confirmation first: nothing is deleted yet.
    expect(screen.getByRole('alertdialog', { name: /Delete Attention Is All You Need/ })).toBeInTheDocument()
    expect((await api.listLibrary()).items.map((item) => item.paper_id)).toContain(paper_id)

    await user.click(screen.getByRole('button', { name: 'Delete paper' }))

    expect(await screen.findByText('Your library is empty')).toBeInTheDocument()
    expect((await api.listLibrary()).items).toEqual([])
  })

  it('cancels deletion when the user backs out of the confirmation', async () => {
    const api = fastMock()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    const user = userEvent.setup()

    renderWithProviders(<AppRoutes />, { api, route: '/library' })

    await user.click(
      await screen.findByRole('button', { name: 'Delete Attention Is All You Need' }),
    )
    await user.click(screen.getByRole('button', { name: 'Cancel' }))

    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect((await api.listLibrary()).items.map((item) => item.paper_id)).toContain(paper_id)
  })

  it('shows an error and keeps the paper when deletion fails', async () => {
    const base = fastMock()
    const { paper_id } = await base.addLibraryPaper('1706.03762')
    const api = {
      ...base,
      deleteLibraryPaper: () =>
        Promise.reject(new ApiError(409, 'paper_processing', 'Paper is still processing.')),
    }
    const user = userEvent.setup()

    renderWithProviders(<AppRoutes />, { api, route: '/library' })

    await user.click(
      await screen.findByRole('button', { name: 'Delete Attention Is All You Need' }),
    )
    await user.click(screen.getByRole('button', { name: 'Delete paper' }))

    const banner = await screen.findByRole('alert')
    expect(banner).toHaveTextContent(/still being processed|still processing/i)
    expect((await base.listLibrary()).items.map((item) => item.paper_id)).toContain(paper_id)
  })
})
