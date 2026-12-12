import { QueryClient } from '@tanstack/react-query'
import { ApiError } from '../api/errors'

function shouldRetry(failureCount: number, error: unknown): boolean {
  // Server responses are deterministic — retrying a 4xx/5xx envelope just
  // delays the error UI. Only transient network failures get one retry.
  if (error instanceof ApiError) return false
  return failureCount < 1
}

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: shouldRetry, refetchOnWindowFocus: false, staleTime: 30_000 },
      mutations: { retry: false },
    },
  })
}

/** Shared client for the running app (tests create their own). */
export const queryClient = createQueryClient()
