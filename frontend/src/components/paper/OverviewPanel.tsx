import type { PaperDetail } from '../../api/types'
import { eyebrow } from '../../lib/styles'
import { safeExternalUrl } from '../../lib/url'

function MetaItem({ label, value }: { label: string; value: string | number | null | undefined }) {
  if (value == null || value === '') return null
  return (
    <div>
      <dt className="text-xs uppercase tracking-[0.1em] text-zinc-600">{label}</dt>
      <dd className="mt-1 text-[15px] text-zinc-400">{value}</dd>
    </div>
  )
}

function GroupHeading({ id, children }: { id: string; children: string }) {
  return (
    <h2 id={id} className={eyebrow}>
      {children}
    </h2>
  )
}

function formatDateTime(value: string | null | undefined): string | null {
  if (!value) return null
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return null
  return date.toLocaleString()
}

/** arXiv abs URL derived from the external id (the detail schema has no `url`). */
function arxivAbsUrl(paper: PaperDetail): string | null {
  if (!paper.external_id) return null
  return safeExternalUrl(`https://arxiv.org/abs/${encodeURIComponent(paper.external_id)}`)
}

export function OverviewPanel({ paper }: { paper: PaperDetail }) {
  const document = paper.document
  const absUrl = arxivAbsUrl(paper)
  const pdfUrl = safeExternalUrl(paper.pdf_url)

  return (
    <div className="space-y-10">
      <section aria-labelledby="abstract-heading">
        <GroupHeading id="abstract-heading">Abstract</GroupHeading>
        {paper.abstract ? (
          <p className="mt-3 max-w-3xl text-[15px] leading-7 text-zinc-300">{paper.abstract}</p>
        ) : (
          <p className="mt-3 text-[15px] text-zinc-500">No abstract was extracted for this paper.</p>
        )}
      </section>

      <section aria-labelledby="details-heading" className="border-t border-zinc-900 pt-8">
        <GroupHeading id="details-heading">Paper details</GroupHeading>
        <dl className="mt-4 grid grid-cols-2 gap-x-8 gap-y-5 sm:grid-cols-3">
          <MetaItem label="arXiv id" value={paper.external_id} />
          <MetaItem label="Published" value={paper.published_at ?? null} />
          <MetaItem label="Year" value={paper.year ?? null} />
          <MetaItem label="Venue" value={paper.venue ?? null} />
          <MetaItem label="DOI" value={paper.doi ?? null} />
          <MetaItem label="Source" value={paper.source} />
          <MetaItem label="Pages" value={document?.page_count ?? null} />
          <MetaItem label="Chunks" value={paper.chunk_count ?? null} />
          <MetaItem label="References" value={paper.references?.length ?? null} />
          <MetaItem label="Index version" value={paper.index_version} />
          <MetaItem label="Added" value={formatDateTime(paper.added_at)} />
        </dl>
        {(absUrl || pdfUrl) && (
          <div className="mt-5 flex flex-wrap gap-5 border-t border-zinc-900 pt-4 text-[13px]">
            {absUrl && (
              <a
                href={absUrl}
                target="_blank"
                rel="noreferrer"
                className="text-zinc-500 underline-offset-4 hover:text-zinc-300 hover:underline"
              >
                arXiv abs ↗
              </a>
            )}
            {pdfUrl && (
              <a
                href={pdfUrl}
                target="_blank"
                rel="noreferrer"
                className="text-zinc-500 underline-offset-4 hover:text-zinc-300 hover:underline"
              >
                PDF ↗
              </a>
            )}
          </div>
        )}
      </section>

      {document?.warnings && document.warnings.length > 0 && (
        <section aria-labelledby="warnings-heading" className="border-t border-zinc-900 pt-8">
          <GroupHeading id="warnings-heading">Extraction warnings</GroupHeading>
          <ul className="mt-3 max-w-3xl space-y-1.5 text-[15px] leading-6 text-amber-200/70">
            {[...new Set(document.warnings)].map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}
