import type { PaperStatus } from '../api/types'

const styles: Record<PaperStatus, { label: string; text: string; dot: string }> = {
  queued: { label: 'Queued', text: 'text-amber-200/70', dot: 'animate-pulse bg-amber-300/60' },
  processing: {
    label: 'Processing',
    text: 'text-amber-200/70',
    dot: 'animate-pulse bg-amber-300/60',
  },
  ready: { label: 'Ready', text: 'text-zinc-500', dot: 'bg-emerald-300/60' },
  failed: { label: 'Failed', text: 'text-red-300/70', dot: 'bg-red-400/60' },
}

export function StatusBadge({ status }: { status: PaperStatus }) {
  const { label, text, dot } = styles[status]
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border border-zinc-800/60 bg-zinc-950/30 px-2 py-0.5 text-[11px] font-medium tracking-wide ${text}`}
      data-status={status}
    >
      <span className={`h-1 w-1 rounded-full ${dot}`} aria-hidden="true" />
      {label}
    </span>
  )
}
