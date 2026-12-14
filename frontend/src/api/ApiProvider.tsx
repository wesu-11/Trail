import type { ReactNode } from 'react'
import { getApi, type TrailApi } from './client'
import { ApiContext } from './context'

/**
 * Provides the TrailApi to the tree. The app uses the HTTP client; tests
 * inject an explicit fake client.
 */
export function ApiProvider({ client, children }: { client?: TrailApi; children: ReactNode }) {
  const api = client ?? getApi()
  return <ApiContext.Provider value={api}>{children}</ApiContext.Provider>
}
