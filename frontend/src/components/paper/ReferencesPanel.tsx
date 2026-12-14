import type { PaperDetail } from '../../api/types'
import { formatReference } from '../../lib/format'
import { EmptyState } from '../EmptyState'

export function ReferencesPanel({ paper }: { paper: PaperDetail }) {
  const references = paper.references ?? []

  if (references.length === 0) {
    return (
      <EmptyState
        title="No references extracted"
        description="The reference list for this paper could not be extracted from the PDF."
      />
    )
  }

  return (
    <div className="max-w-3xl">
      <p className="text-[13px] text-zinc-600">
        {references.length} reference{references.length === 1 ? '' : 's'} stored with this paper
      </p>
      <ol className="mt-3 divide-y divide-zinc-900">
        {references.map((reference, index) => (
          <li
            key={`${index}-${formatReference(reference).slice(0, 40)}`}
            className="flex gap-4 py-3 text-[15px] leading-6"
          >
            <span className="w-6 shrink-0 text-right font-mono text-[13px] text-zinc-700">
              {index + 1}
            </span>
            <span className="text-zinc-400">{formatReference(reference)}</span>
          </li>
        ))}
      </ol>
    </div>
  )
}
