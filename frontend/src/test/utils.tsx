import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, type RenderOptions } from '@testing-library/react'
import type { ReactElement, ReactNode } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { ApiProvider } from '../api/ApiProvider'
import type { TrailApi } from '../api/client'

/**
 * Render UI with an explicit API client (a fast mock or a fake), a fresh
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

/** A mock client with zero simulated latency for fast, deterministic tests. */
export { createMockClient } from '../api/mock/mockClient'
