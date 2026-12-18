import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { AskResponse, Citation } from '../api/types'
import { eyebrow } from '../lib/styles'
import { safeExternalUrl } from '../lib/url'

function formatPages(citation: Citation): string | null {
  if (citation.page_start == null) return null
  if (citation.page_end == null || citation.page_end === citation.page_start) {
    return `p. ${citation.page_start}`
  }
  return `pp. ${citation.page_start}–${citation.page_end}`
}

/**
 * Citation contract: the answer prose is rendered verbatim and is never
 * scanned for citation markers. Ordinary academic bracketed references like
 * [1] or [2] in generated text therefore stay plain text. Trail's own sources
 * are represented solely by `response.citations`, rendered as the separate
 * numbered evidence list below the answer.
 */
function renderAnswerText(answer: string): ReactNode {
  return answer
}

/**
 * Machine-readable backend warnings (rejected claims, repair outcomes) are
 * rendered as short human sentences; unknown warnings stay verbatim so the
 * backend can add new ones without a frontend deploy.
 */
function formatWarning(warning: string): string {
  if (warning === 'repair_attempted') {
    return 'An automatic repair attempt was made to recover missing evidence.'
  }
  if (warning === 'repair_outcome:recovered') {
    return 'The repair recovered additional verified evidence.'
  }
  if (warning === 'repair_outcome:partial') {
    return 'The repair recovered some evidence; other claims remain unverified.'
  }
  if (warning === 'repair_outcome:no_improvement') {
    return 'The repair did not recover additional evidence.'
  }
  if (warning.startsWith('repair_recovered_claims:')) {
    return `${warning.slice('repair_recovered_claims:'.length)} additional claim(s) were verified.`
  }
  if (warning.startsWith('repair_unresolved_claims:')) {
    return `${warning.slice('repair_unresolved_claims:'.length)} claim(s) could not be verified and are omitted.`
  }
  if (warning.startsWith('repair_failed:')) {
    const code = warning.slice('repair_failed:'.length).replaceAll('_', ' ')
    return `The repair attempt failed (${code}); the verified part of the answer is shown.`
  }
  if (warning.startsWith('claim_dropped:')) {
    const reason = warning.slice('claim_dropped:'.length).replaceAll('_', ' ')
    return `A claim was rejected during verification (${reason}).`
  }
  return warning
}

function Warnings({ warnings }: { warnings: string[] }) {
  if (warnings.length === 0) return null
  return (
    <div className="border-l-2 border-amber-500/40 bg-amber-950/10 px-4 py-2.5" role="status">
      <p className="text-[13px] font-medium text-amber-300/80">Warnings</p>
      <ul className="mt-1 space-y-0.5 text-[13px] text-amber-200/60">
        {warnings.map((warning, index) => (
          <li key={`${warning}-${index}`}>{formatWarning(warning)}</li>
        ))}
      </ul>
    </div>
  )
}

function VerificationState({ status }: { status: AskResponse['verification_status'] }) {
  const map: Record<string, { label: string; className: string }> = {
    verified: { label: 'Verified answer', className: 'text-emerald-200/70' },
    partial: { label: 'Partial — verified evidence only', className: 'text-amber-200/70' },
    failed: { label: 'Verification failed', className: 'text-red-300/70' },
    insufficient: { label: 'Insufficient evidence', className: 'text-amber-200/70' },
  }
  const entry = map[status] ?? { label: status, className: 'text-zinc-400' }
  return (
    <span
      className={`inline-flex items-center gap-1.5 text-[11px] font-medium tracking-wide ${entry.className}`}
    >
      <span className="h-1 w-1 rounded-full bg-current" aria-hidden="true" />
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
    <details className="text-[13px] text-zinc-600">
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
  const rootRef = useRef<HTMLDivElement | null>(null)

  // Move focus to the finished answer so keyboard and screen-reader users are
  // not left on the (now replaced) loading indicator or submit button.
  useEffect(() => {
    rootRef.current?.focus({ preventScroll: true })
  }, [])

  const citations = response.citations
  const insufficient =
    response.insufficient_evidence || response.verification_status === 'insufficient'

  function goToCitation(n: number) {
    setActive(n)
    const target = document.getElementById(`evidence-${n}`)
    if (!target) return
    const reduceMotion =
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
    target.scrollIntoView({
      behavior: reduceMotion ? 'auto' : 'smooth',
      block: 'center',
    })
    // Move focus with the viewport so keyboard/screen-reader users land on
    // the evidence they activated instead of staying on the source button.
    target.focus({ preventScroll: true })
  }

  if (insufficient) {
    return (
      <div
        ref={rootRef}
        tabIndex={-1}
        className="space-y-4 focus:outline-none"
        data-testid="insufficient-answer"
      >
        <div className="border-l-2 border-amber-500/50 bg-amber-950/15 px-4 py-3">
          <div className="flex items-center gap-2">
            <VerificationState status="insufficient" />
          </div>
          <p className="mt-2 whitespace-pre-wrap break-words text-[15px] leading-6 text-amber-100/80">
            {response.answer}
          </p>
          <p className="mt-1.5 text-[13px] leading-5 text-amber-400/60">
            Trail only answers from passages retrieved inside this paper, and shows no citations it
            could not verify. Try rephrasing the question.
          </p>
        </div>
        <Warnings warnings={response.warnings ?? []} />
        <RunDetails response={response} />
      </div>
    )
  }

  return (
    <div
      ref={rootRef}
      tabIndex={-1}
      className="space-y-6 focus:outline-none"
      data-testid="answer-view"
    >
      <div className="flex flex-wrap items-center gap-3">
        <VerificationState status={response.verification_status} />
        {response.latency_ms != null && (
          <span className="text-[13px] text-zinc-600">{(response.latency_ms / 1000).toFixed(1)}s</span>
        )}
      </div>

      <Warnings warnings={response.warnings ?? []} />

      <div className="rounded-md border border-zinc-800/80 bg-zinc-950/50 px-5 py-4">
        <p className={eyebrow}>Answer</p>
        <p
          className="mt-2 whitespace-pre-wrap break-words text-[15px] leading-7 text-zinc-200"
          data-testid="answer-text"
        >
          {renderAnswerText(response.answer)}
        </p>
      </div>

      {/* Separate numbered evidence list: the only representation of Trail's
          sources. Numbers here are Trail's citation indices, not markers
          parsed out of the answer text. */}
      {citations.length > 0 && (
        <nav aria-label="Citation sources" className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[13px] text-zinc-600">Sources</span>
          {citations.map((citation, index) => {
            const n = index + 1
            return (
              <button
                key={`${citation.chunk_id}-${index}`}
                type="button"
                onClick={() => goToCitation(n)}
                aria-label={`Go to source ${n}`}
                className={`rounded px-1.5 py-0.5 text-[13px] font-medium transition-colors ${
                  active === n
                    ? 'bg-indigo-400/20 text-indigo-300'
                    : 'text-zinc-500 hover:bg-zinc-900 hover:text-zinc-300'
                }`}
              >
                {n}
              </button>
            )
          })}
        </nav>
      )}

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
                  key={`${citation.chunk_id}-${index}`}
                  id={`evidence-${n}`}
                  data-testid={`evidence-card-${n}`}
                  tabIndex={-1}
                  className={`scroll-mt-24 py-4 transition-colors first:pt-0 focus:outline-none ${
                    isActive ? 'bg-indigo-400/[0.04]' : ''
                  }`}
                >
                  <div className="flex items-center justify-between gap-3">
                    <span
                      className={`inline-flex h-5 min-w-5 items-center justify-center rounded px-1 text-[13px] font-medium ${
                        isActive ? 'bg-indigo-400/20 text-indigo-300' : 'text-zinc-500'
                      }`}
                    >
                      {n}
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-xs text-emerald-300/60">
                      <span className="h-1 w-1 rounded-full bg-emerald-300/60" aria-hidden="true" />
                      {citation.support_status}
                    </span>
                  </div>

                  <blockquote className="mt-2 break-words border-l border-indigo-400/30 pl-3 text-[15px] leading-6 text-zinc-300">
                    “{citation.quote}”
                  </blockquote>

                  <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 pl-3 text-xs text-zinc-600">
                    <span className="max-w-full truncate text-zinc-500" title={citation.title}>
                      {citation.title}
                    </span>
                    <span className="text-zinc-500">{citation.section_path ?? 'Section unavailable'}</span>
                    <span>{pages ?? 'Page unavailable'}</span>
                    <span className="font-mono" title={citation.chunk_id}>
                      chunk {citation.chunk_id.slice(0, 8)}…
                    </span>
                    {safeExternalUrl(paperUrl) && (
                      <a
                        href={safeExternalUrl(paperUrl) as string}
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
