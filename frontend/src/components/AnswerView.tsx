import { useState, type ReactNode } from 'react'
import type { AskResponse, Citation } from '../api/types'
import { eyebrow } from '../lib/styles'

function formatPages(citation: Citation): string | null {
  if (citation.page_start == null) return null
  if (citation.page_end == null || citation.page_end === citation.page_start) {
    return `p. ${citation.page_start}`
  }
  return `pp. ${citation.page_start}–${citation.page_end}`
}

/**
 * Render answer prose with clickable [n] citation markers. Markers only become
 * buttons when `n` matches a real citation index — text the backend did not
 * annotate is left untouched.
 */
function renderAnswerText(
  answer: string,
  citationCount: number,
  onCite: (n: number) => void,
): ReactNode {
  const parts = answer.split(/(\[\d+\])/g)
  return parts.map((part, index) => {
    const match = part.match(/^\[(\d+)\]$/)
    if (match) {
      const n = Number(match[1])
      if (n >= 1 && n <= citationCount) {
        return (
          <button
            key={index}
            type="button"
            onClick={() => onCite(n)}
            aria-label={`Show source ${n}`}
            className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded bg-indigo-400/15 px-1 align-middle text-xs font-medium text-indigo-300 transition-colors hover:bg-indigo-400/25"
          >
            {n}
          </button>
        )
      }
    }
    return <span key={index}>{part}</span>
  })
}

function VerificationState({ status }: { status: AskResponse['verification_status'] }) {
  const map: Record<string, { label: string; className: string }> = {
    verified: { label: 'Verified answer', className: 'text-emerald-300/90' },
    partial: { label: 'Partial — verified evidence only', className: 'text-amber-300/90' },
    failed: { label: 'Verification failed', className: 'text-red-300/90' },
    insufficient: { label: 'Insufficient evidence', className: 'text-amber-300/90' },
  }
  const entry = map[status] ?? { label: status, className: 'text-zinc-400' }
  return (
    <span className={`inline-flex items-center gap-1.5 text-xs font-medium ${entry.className}`}>
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {entry.label}
    </span>
  )
}

function RunDetails({ response }: { response: AskResponse }) {
  const rows: Array<[string, string | undefined | null]> = [
    ['answer_id', response.answer_id],
    ['provider', response.provider],
    ['model', response.model],
    ['prompt_version', response.prompt_version],
    ['embedding_model', response.embedding_model],
    ['index_version', response.index_version],
    ['chunking_version', response.chunking_version],
    ['latency_ms', response.latency_ms != null ? String(response.latency_ms) : undefined],
  ]
  const present = rows.filter(([, value]) => value)
  if (present.length === 0) return null
  return (
    <details className="text-xs text-zinc-600">
      <summary className="cursor-pointer select-none text-zinc-600 hover:text-zinc-400">
        Run details
      </summary>
      <dl className="mt-2 grid grid-cols-1 gap-1 sm:grid-cols-2">
        {present.map(([label, value]) => (
          <div key={label} className="flex gap-2">
            <dt className="w-36 shrink-0 text-zinc-700">{label}</dt>
            <dd className="truncate text-zinc-600" title={String(value)}>
              {value}
            </dd>
          </div>
        ))}
      </dl>
    </details>
  )
}

/**
 * Full answer surface: verification state, the answer with clickable citation
 * markers, warnings for partial answers, an insufficient-evidence callout, and
 * an evidence panel showing each quoted source (section, pages, paper link).
 */
export function AnswerView({
  response,
  paperUrl,
}: {
  response: AskResponse
  paperUrl?: string | null
}) {
  const [active, setActive] = useState<number | null>(null)

  const citations = response.citations
  const insufficient =
    response.insufficient_evidence || response.verification_status === 'insufficient'

  function goToCitation(n: number) {
    setActive(n)
    document.getElementById(`evidence-${n}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  if (insufficient) {
    return (
      <div className="space-y-4" data-testid="insufficient-answer">
        <div className="border-l-2 border-amber-500/50 bg-amber-950/15 px-4 py-3">
          <div className="flex items-center gap-2">
            <VerificationState status="insufficient" />
          </div>
          <p className="mt-2 text-sm leading-6 text-amber-100/80">{response.answer}</p>
          <p className="mt-1.5 text-xs leading-5 text-amber-400/60">
            Trail only answers from passages retrieved inside this paper, and shows no citations it
            could not verify. Try rephrasing the question.
          </p>
        </div>
        <RunDetails response={response} />
      </div>
    )
  }

  return (
    <div className="space-y-6" data-testid="answer-view">
      <div className="flex flex-wrap items-center gap-3">
        <VerificationState status={response.verification_status} />
        {response.latency_ms != null && (
          <span className="text-xs text-zinc-600">{(response.latency_ms / 1000).toFixed(1)}s</span>
        )}
      </div>

      {response.warnings && response.warnings.length > 0 && (
        <div className="border-l-2 border-amber-500/40 bg-amber-950/10 px-4 py-2.5" role="status">
          <p className="text-xs font-medium text-amber-300/80">Warnings</p>
          <ul className="mt-1 space-y-0.5 text-xs text-amber-200/60">
            {response.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="rounded-md border border-zinc-800/80 bg-zinc-950/50 px-5 py-4">
        <p className={eyebrow}>Answer</p>
        <p className="mt-2 text-[15px] leading-7 text-zinc-200" data-testid="answer-text">
          {renderAnswerText(response.answer, citations.length, goToCitation)}
        </p>
        {citations.length > 0 && (
          <div className="mt-4 flex flex-wrap items-center gap-1.5 border-t border-zinc-900 pt-3">
            <span className="mr-1 text-xs text-zinc-600">Sources</span>
            {citations.map((citation, index) => {
              const n = index + 1
              return (
                <button
                  key={citation.chunk_id}
                  type="button"
                  onClick={() => goToCitation(n)}
                  aria-label={`Go to source ${n}`}
                  className={`rounded px-1.5 py-0.5 text-xs font-medium transition-colors ${
                    active === n
                      ? 'bg-indigo-400/20 text-indigo-300'
                      : 'text-zinc-500 hover:bg-zinc-900 hover:text-zinc-300'
                  }`}
                >
                  {n}
                </button>
              )
            })}
          </div>
        )}
      </div>

      {citations.length > 0 && (
        <div>
          <h3 className={eyebrow}>
            Evidence · {citations.length} verified {citations.length === 1 ? 'source' : 'sources'}
          </h3>
          <div className="mt-3 divide-y divide-zinc-900">
            {citations.map((citation, index) => {
              const n = index + 1
              const pages = formatPages(citation)
              const isActive = active === n
              return (
                <div
                  key={citation.chunk_id}
                  id={`evidence-${n}`}
                  data-testid={`evidence-card-${n}`}
                  className={`scroll-mt-24 py-4 transition-colors first:pt-0 ${
                    isActive ? 'bg-indigo-400/[0.04]' : ''
                  }`}
                >
                  <div className="flex items-center justify-between gap-3">
                    <span
                      className={`inline-flex h-5 min-w-5 items-center justify-center rounded px-1 text-xs font-medium ${
                        isActive ? 'bg-indigo-400/20 text-indigo-300' : 'text-zinc-500'
                      }`}
                    >
                      {n}
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-[11px] text-emerald-400/70">
                      <span className="h-1 w-1 rounded-full bg-emerald-400/70" />
                      {citation.support_status}
                    </span>
                  </div>

                  <blockquote className="mt-2 border-l border-indigo-400/30 pl-3 text-sm leading-6 text-zinc-300">
                    “{citation.quote}”
                  </blockquote>

                  <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 pl-3 text-[11px] text-zinc-600">
                    <span className="max-w-full truncate text-zinc-500" title={citation.title}>
                      {citation.title}
                    </span>
                    <span className="text-zinc-500">{citation.section_path ?? 'Section unavailable'}</span>
                    <span>{pages ?? 'Page unavailable'}</span>
                    <span className="font-mono" title={citation.chunk_id}>
                      chunk {citation.chunk_id.slice(0, 8)}…
                    </span>
                    {paperUrl && (
                      <a
                        href={paperUrl}
                        target="_blank"
                        rel="noreferrer"
                        className="text-zinc-500 underline-offset-4 hover:text-zinc-300 hover:underline"
                      >
                        arXiv ↗
                      </a>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}

      <RunDetails response={response} />
    </div>
  )
}
