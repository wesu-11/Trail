import { createContext, useContext } from 'react'
import type { TrailApi } from './client'

export const ApiContext = createContext<TrailApi | null>(null)

export function useApi(): TrailApi {
  const api = useContext(ApiContext)
  if (!api) throw new Error('useApi must be used inside <ApiProvider>')
  return api
}
