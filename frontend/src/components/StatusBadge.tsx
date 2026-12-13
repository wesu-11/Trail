import type { PaperStatus } from '../api/types'

const styles: Record<PaperStatus, { label: string; text: string; dot: string }> = {
  processing: { label: 'Processing', text: 'text-amber-300/90', dot: 'animate-pulse bg-amber-400/80' },
  ready: { label: 'Ready', text: 'text-emerald-300/90', dot: 'bg-emerald-400/80' },
  failed: { label: 'Failed', text: 'text-red-300/90', dot: 'bg-red-400/80' },
}

export function StatusBadge({ status }: { status: PaperStatus }) {
  const { label, text, dot } = styles[status]
  return (
    <span
      className={`inline-flex items-center gap-1.5 text-xs font-medium ${text}`}
      data-status={status}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {label}
    </span>
  )
}
