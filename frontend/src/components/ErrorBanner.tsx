import { ApiError, describeError } from '../api/errors'
import { btnSmall } from '../lib/styles'

/**
 * Consistent error surface for every failed request: a friendly explanation,
 * the machine-readable code/status for debugging, and an optional Retry.
 */
export function ErrorBanner({
  error,
  onRetry,
  compact = false,
}: {
  error: unknown
  onRetry?: () => void
  compact?: boolean
}) {
  const message = describeError(error)
  const detail = error instanceof ApiError ? error.message : null
  const showDetail = detail && detail !== message

  return (
    <div
      role="alert"
      className={`border-l-2 border-red-500/60 bg-red-950/20 ${compact ? 'px-3 py-2' : 'px-4 py-3'}`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-[15px] font-medium text-red-300/90">{message}</p>
          {showDetail && <p className="mt-1 text-[13px] text-red-400/70">{detail}</p>}
          {error instanceof ApiError && (
            <p className="mt-1 font-mono text-xs text-red-400/50">
              {error.code}
              {error.status > 0 ? ` · HTTP ${error.status}` : ''}
            </p>
          )}
        </div>
        {onRetry && (
          <button type="button" onClick={onRetry} className={btnSmall}>
            Retry
          </button>
        )}
      </div>
    </div>
  )
}
