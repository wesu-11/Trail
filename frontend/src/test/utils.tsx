import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, type RenderOptions } from '@testing-library/react'
import type { ReactElement, ReactNode } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { ApiProvider } from '../api/ApiProvider'
import type { TrailApi } from '../api/client'

/**
 * Render UI with an explicit API client (a fake or a test double), a fresh
 * no-retry query client, and a memory router.
 */
export function renderWithProviders(
  ui: ReactElement,
  options: { api: TrailApi; route?: string } & Omit<RenderOptions, 'wrapper'> = {
    api: undefined as unknown as TrailApi,
  },
) {
  const { api, route = '/', ...renderOptions } = options

  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, refetchOnWindowFocus: false },
      mutations: { retry: false },
    },
  })

  function Wrapper({ children }: { children: ReactNode }) {
    return (
      <ApiProvider client={api}>
        <QueryClientProvider client={queryClient}>
          <MemoryRouter initialEntries={[route]}>{children}</MemoryRouter>
        </QueryClientProvider>
      </ApiProvider>
    )
  }

  return render(ui, { wrapper: Wrapper, ...renderOptions })
}

/** Deterministic fake TrailApi with zero simulated latency for fast tests. */
export { createFakeApi } from './fakeApi'
