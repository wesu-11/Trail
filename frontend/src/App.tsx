import { useEffect } from 'react'
import { BrowserRouter } from 'react-router-dom'
import { ApiProvider } from './api/ApiProvider'
import { useApi } from './api/context'
import { queryClient } from './lib/queryClient'
import { QueryClientProvider } from '@tanstack/react-query'
import { AppRoutes } from './routes'

/**
 * Establishes the anonymous browser session on open. The backend sets an
 * HttpOnly browser-session cookie on the first API response (and scopes
 * the library to it), so this lightweight library call — errors ignored,
 * the health indicator reports outages — ensures a session exists before
 * the user interacts. The cookie persists across refreshes/navigation;
 * a fresh browser session receives a new, empty library. No login.
 */
function SessionBootstrap() {
  const api = useApi()
  useEffect(() => {
    void api.listLibrary({ limit: 1 }).catch(() => undefined)
  }, [api])
  return null
}

export default function App() {
  return (
    <ApiProvider>
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <SessionBootstrap />
          <AppRoutes />
        </BrowserRouter>
      </QueryClientProvider>
    </ApiProvider>
  )
}
