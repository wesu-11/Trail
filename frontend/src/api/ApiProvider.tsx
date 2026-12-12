import type { ReactNode } from 'react'
import { getApi, type TrailApi } from './client'
import { ApiContext } from './context'
import { useApiMode } from './mode'

/**
 * Provides the active TrailApi to the tree. In the app it follows the current
 * API mode; in tests an explicit fake client can be injected.
 */
export function ApiProvider({ client, children }: { client?: TrailApi; children: ReactNode }) {
  const mode = useApiMode()
  const api = client ?? getApi(mode)
  return <ApiContext.Provider value={api}>{children}</ApiContext.Provider>
}
