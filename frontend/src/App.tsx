import { BrowserRouter } from 'react-router-dom'
import { ApiProvider } from './api/ApiProvider'
import { queryClient } from './lib/queryClient'
import { QueryClientProvider } from '@tanstack/react-query'
import { AppRoutes } from './routes'

export default function App() {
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
