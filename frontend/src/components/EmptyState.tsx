import type { ReactNode } from 'react'

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string
  description?: string
  action?: ReactNode
}) {
  return (
    <div className="border-t border-zinc-900 px-1 py-10 text-center">
      <p className="text-[15px] font-medium text-zinc-400">{title}</p>
      {description && <p className="mx-auto mt-1.5 max-w-md text-[15px] leading-6 text-zinc-600">{description}</p>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  )
}
