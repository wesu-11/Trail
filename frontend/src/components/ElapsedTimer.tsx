import { useEffect, useState } from 'react'

/**
 * Ticking elapsed-time display for synchronous operations (ingestion, ask).
 * The contracts say these requests can take seconds to minutes, so the UI
 * shows how long the user has been waiting.
 */
export function ElapsedTimer({
  startedAt,
  className = 'tabular-nums',
}: {
  startedAt: number
  className?: string
}) {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 100)
    return () => clearInterval(id)
  }, [])

  const seconds = Math.max(0, (now - startedAt) / 1000)
  return <span className={className}>{seconds.toFixed(1)}s</span>
}
