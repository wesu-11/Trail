import { useCallback, useEffect, useRef } from 'react'

/** True for AbortError/DOMException from a cancelled request. */
export function isAbortError(error: unknown): boolean {
  return (
    typeof error === 'object' &&
    error !== null &&
    (error as { name?: unknown }).name === 'AbortError'
  )
}

export interface PendingRequest {
  /** Abort the previous request (if any) and start a new one. */
  begin(): AbortController
  /** True while `controller` is still the newest request of this component. */
  isCurrent(controller: AbortController): boolean
}

/**
 * One in-flight request per component, aborted when superseded or unmounted.
 *
 * `isCurrent` is the stale-response guard: even if a transport ignores the
 * abort signal and resolves an old request, its handler can no longer
 * overwrite the state written by a newer one.  Cleanup runs on unmount, so a
 * response arriving after navigation is ignored.
 */
export function usePendingRequest(): PendingRequest {
  const current = useRef<AbortController | null>(null)

  useEffect(
    () => () => {
      current.current?.abort()
      current.current = null
    },
    [],
  )

  const begin = useCallback(() => {
    current.current?.abort()
    const controller = new AbortController()
    current.current = controller
    return controller
  }, [])

  const isCurrent = useCallback(
    (controller: AbortController) => current.current === controller,
    [],
  )

  return { begin, isCurrent }
}
