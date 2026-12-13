import { useEffect } from 'react'
import { BrowserRouter } from 'react-router-dom'
import { ApiProvider } from './api/ApiProvider'
import { useApiMode } from './api/mode'
import { queryClient } from './lib/queryClient'
import { QueryClientProvider } from '@tanstack/react-query'
import { AppRoutes } from './routes'

export default function App() {
  const mode = useApiMode()

  // Switching mock ↔ real changes the data source entirely; drop cached
  // responses so the UI never shows one backend's data under the other.
  useEffect(() => {
    queryClient.clear()
  }, [mode])

  return (
    <ApiProvider>
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </QueryClientProvider>
    </ApiProvider>
  )
}
