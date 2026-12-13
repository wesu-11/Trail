import { useSyncExternalStore } from 'react'

/**
 * API mode: "mock" serves in-memory fixture responses, "real" talks to the
 * backend over HTTP. Default comes from VITE_API_MODE (mock when unset) and
 * can be overridden at runtime from the header toggle; the override persists
 * in localStorage so a reload keeps the choice.
 */
export type ApiMode = 'mock' | 'real'

const STORAGE_KEY = 'trail.api.mode'
const listeners = new Set<() => void>()

function readInitialMode(): ApiMode {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    if (stored === 'mock' || stored === 'real') return stored
  } catch {
    // localStorage unavailable (private mode, tests): fall through to env.
  }
  return import.meta.env.VITE_API_MODE === 'real' ? 'real' : 'mock'
}

let currentMode: ApiMode = readInitialMode()

export function getApiMode(): ApiMode {
  return currentMode
}

export function setApiMode(next: ApiMode): void {
  if (next === currentMode) return
  currentMode = next
  try {
    localStorage.setItem(STORAGE_KEY, next)
  } catch {
    // Ignore storage failures; the in-memory mode still applies.
  }
  for (const listener of listeners) listener()
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

/** React hook: re-renders the component whenever the API mode changes. */
export function useApiMode(): ApiMode {
  return useSyncExternalStore(subscribe, getApiMode, getApiMode)
}
