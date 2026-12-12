import type { PaperDetail } from '../../api/types'
import { eyebrow } from '../../lib/styles'
import { safeExternalUrl } from '../../lib/url'

function MetaItem({ label, value }: { label: string; value: string | number | null | undefined }) {
  if (value == null || value === '') return null
  return (
    <div>
      <dt className="text-[11px] uppercase tracking-[0.1em] text-zinc-600">{label}</dt>
      <dd className="mt-1 text-sm text-zinc-400">{value}</dd>
    </div>
  )
}

function GroupHeading({ children }: { children: string }) {
  return <h2 className={eyebrow}>{children}</h2>
}

export function OverviewPanel({ paper }: { paper: PaperDetail }) {
  return (
    <div className="space-y-10">
      <section aria-labelledby="abstract-heading">
        <GroupHeading>Abstract</GroupHeading>
        {paper.abstract ? (
          <p className="mt-3 max-w-3xl text-[15px] leading-7 text-zinc-300">{paper.abstract}</p>
        ) : (
          <p className="mt-3 text-sm text-zinc-500">No abstract was extracted for this paper.</p>
        )}
      </section>

      <section aria-labelledby="details-heading" className="border-t border-zinc-900 pt-8">
        <GroupHeading>Paper details</GroupHeading>
        <dl className="mt-4 grid grid-cols-2 gap-x-8 gap-y-5 sm:grid-cols-3">
          <MetaItem label="arXiv id" value={paper.external_id ?? null} />
          <MetaItem label="Published" value={paper.published ?? null} />
          <MetaItem label="Year" value={paper.year ?? null} />
          <MetaItem label="Venue" value={paper.venue ?? null} />
          <MetaItem label="DOI" value={paper.doi ?? null} />
          <MetaItem label="Source" value={paper.source ?? null} />
          <MetaItem label="Pages" value={paper.page_count ?? null} />
          <MetaItem label="Chunks" value={paper.chunk_count ?? null} />
          <MetaItem label="References" value={paper.references_count ?? null} />
          <MetaItem
            label="Processing time"
            value={
              paper.processing_time_ms != null
                ? `${(paper.processing_time_ms / 1000).toFixed(1)}s`
                : null
            }
          />
          <MetaItem label="Index version" value={paper.index_version ?? null} />
          <MetaItem
            label="Added"
            value={paper.added_at ? new Date(paper.added_at).toLocaleString() : null}
          />
        </dl>
        {(safeExternalUrl(paper.url) || safeExternalUrl(paper.pdf_url)) && (
          <div className="mt-5 flex flex-wrap gap-5 border-t border-zinc-900 pt-4 text-xs">
            {safeExternalUrl(paper.url) && (
              <a
                href={safeExternalUrl(paper.url) as string}
                target="_blank"
                rel="noreferrer"
                className="text-zinc-500 underline-offset-4 hover:text-zinc-300 hover:underline"
              >
                arXiv abs ↗
              </a>
            )}
            {safeExternalUrl(paper.pdf_url) && (
              <a
                href={safeExternalUrl(paper.pdf_url) as string}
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

      <section aria-labelledby="sections-heading" className="border-t border-zinc-900 pt-8">
        <GroupHeading>Sections</GroupHeading>
        {paper.sections && paper.sections.length > 0 ? (
          <ul className="mt-3 divide-y divide-zinc-900/80">
            {paper.sections.map((section) => (
              <li
                key={section.path}
                className="flex items-center justify-between gap-4 py-2 text-sm"
                style={{ paddingLeft: `${Math.min(section.level ?? 0, 4) * 14}px` }}
              >
                <span className="truncate text-zinc-400">{section.path}</span>
                <span className="flex shrink-0 items-center gap-3 text-xs text-zinc-600">
                  {section.chunk_count != null && (
                    <span>
                      {section.chunk_count} chunk{section.chunk_count === 1 ? '' : 's'}
                    </span>
                  )}
                  {section.page_start != null && (
                    <span>
                      p. {section.page_start}
                      {section.page_end != null && section.page_end !== section.page_start
                        ? `–${section.page_end}`
                        : ''}
                    </span>
                  )}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-3 text-sm text-zinc-500">Section structure was not available.</p>
        )}
      </section>
    </div>
  )
}
