import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { waitForIngestion } from '../api/addPaper'
import { useApi } from '../api/context'
import type { PaperDetail } from '../api/types'
import { normalizeAuthors } from '../lib/authors'
import { ingestionRefetchInterval } from '../lib/polling'
import { safeExternalUrl } from '../lib/url'
import { DeletePaperButton } from '../components/DeletePaperButton'
import { ErrorBanner } from '../components/ErrorBanner'
import { Spinner } from '../components/Spinner'
import { StatusBadge } from '../components/StatusBadge'
import { PaperSkeleton } from '../components/Skeleton'
import { AskPanel } from '../components/paper/AskPanel'
import { OverviewPanel } from '../components/paper/OverviewPanel'
import { ReferencesPanel } from '../components/paper/ReferencesPanel'
import { SearchPanel } from '../components/paper/SearchPanel'
import {
  btnSecondary,
  tabButton,
  tabButtonActive,
  tabButtonInactive,
} from '../lib/styles'

type Tab = 'overview' | 'references' | 'search' | 'ask'

const TABS: Array<{ id: Tab; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'references', label: 'References' },
  { id: 'search', label: 'Search' },
  { id: 'ask', label: 'Ask' },
]

function arxivUrl(paper: PaperDetail): string | null {
  if (!paper.external_id) return null
  return safeExternalUrl(`https://arxiv.org/abs/${encodeURIComponent(paper.external_id)}`)
}

function authorsLine(paper: PaperDetail): string | null {
  const authors = normalizeAuthors(paper.authors)
  return authors.length === 0 ? null : authors.join(', ')
}

function BackLink() {
  return (
    <Link
      to="/library"
      className="text-[13px] text-zinc-600 underline-offset-4 transition-colors hover:text-zinc-400 hover:underline"
    >
      ← Library
    </Link>
  )
}

export function PaperPage() {
  const { paperId } = useParams<{ paperId: string }>()
  const navigate = useNavigate()
  const api = useApi()
  const queryClient = useQueryClient()
  const [tab, setTab] = useState<Tab>('overview')
  const [retrying, setRetrying] = useState(false)
  const [retryError, setRetryError] = useState<unknown>(null)
  const retryController = useRef<AbortController | null>(null)
  const mounted = useRef(true)

  useEffect(() => () => {
    mounted.current = false
    retryController.current?.abort()
  }, [])

  const paperQuery = useQuery({
    queryKey: ['paper', paperId],
    enabled: Boolean(paperId),
    // The query signal cancels the read when the route unmounts.
    queryFn: ({ signal }) => api.getPaper(paperId as string, signal),
    refetchInterval: (query) =>
      ingestionRefetchInterval(query.state.data?.status, query),
  })

  // The list view caches the same paper row; once processing settles here,
  // mark it stale so navigating back never shows a queued/processing ghost.
  const paperStatus = paperQuery.data?.status
  useEffect(() => {
    if (paperStatus === 'ready' || paperStatus === 'failed') {
      void queryClient.invalidateQueries({ queryKey: ['library'] })
    }
  }, [paperStatus, queryClient])

  if (!paperQuery.data) {
    if (paperQuery.isError) {
      return (
        <div className="space-y-4">
          <BackLink />
          <ErrorBanner error={paperQuery.error} onRetry={() => void paperQuery.refetch()} />
        </div>
      )
    }
    return (
      <div className="space-y-6">
        <BackLink />
        <PaperSkeleton />
      </div>
    )
  }

  const paper = paperQuery.data
  const ready = paper.status === 'ready'
  const url = arxivUrl(paper)
  const authors = authorsLine(paper)

  const enabledTabs = TABS.filter(
    (entry) => ready || (entry.id !== 'search' && entry.id !== 'ask'),
  )

  function handleTabKeyDown(event: KeyboardEvent<HTMLButtonElement>, id: Tab) {
    const keys = ['ArrowLeft', 'ArrowRight', 'Home', 'End']
    if (!keys.includes(event.key)) return
    event.preventDefault()
    const current = enabledTabs.findIndex((entry) => entry.id === id)
    let next = current
    if (event.key === 'ArrowRight') next = (current + 1) % enabledTabs.length
    if (event.key === 'ArrowLeft') next = (current - 1 + enabledTabs.length) % enabledTabs.length
    if (event.key === 'Home') next = 0
    if (event.key === 'End') next = enabledTabs.length - 1
    const target = enabledTabs[next]
    setTab(target.id)
    document.getElementById(`tab-${target.id}`)?.focus()
  }

  async function handleRetry() {
    if (!paper?.external_id) return
    retryController.current?.abort()
    const controller = new AbortController()
    retryController.current = controller
    setRetrying(true)
    setRetryError(null)
    try {
      const accepted = await api.retryLibraryPaper(paper.paper_id)
      await waitForIngestion(api, accepted, { signal: controller.signal })
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['paper', paperId] }),
        queryClient.invalidateQueries({ queryKey: ['library'] }),
      ])
    } catch (error) {
      if (!mounted.current || controller.signal.aborted) return
      setRetryError(error)
    } finally {
      if (mounted.current) setRetrying(false)
    }
  }

  return (
    <div className="space-y-8">
      <div className="space-y-4">
        <BackLink />
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0 max-w-3xl">
            <h1 className="text-2xl font-medium leading-snug tracking-tight text-zinc-100">
              {paper.title}
            </h1>
            {authors && <p className="mt-2 text-[15px] leading-6 text-zinc-500">{authors}</p>}
            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-[13px]">
              <StatusBadge status={paper.status} />
              {paper.external_id && (
                <span className="font-mono text-zinc-600">arXiv:{paper.external_id}</span>
              )}
              {paper.year && <span className="text-zinc-600">{paper.year}</span>}
            </div>
          </div>
          <div className="flex shrink-0 flex-col items-end gap-2">
            {url && (
              <a
                href={url}
                target="_blank"
                rel="noreferrer"
                className="text-[13px] text-zinc-500 underline-offset-4 hover:text-zinc-300 hover:underline"
              >
                arXiv ↗
              </a>
            )}
            <DeletePaperButton
              paperId={paper.paper_id}
              title={paper.title}
              onDeleted={() => void navigate('/library', { replace: true })}
            />
          </div>
        </div>
      </div>

      {/* A failed background poll keeps the last good detail visible. */}
      {paperQuery.isError && (
        <ErrorBanner error={paperQuery.error} onRetry={() => void paperQuery.refetch()} />
      )}

      {(paper.status === 'queued' || paper.status === 'processing') && (
        <div
          className="flex flex-wrap items-center gap-2 border-l-2 border-amber-500/50 bg-amber-950/15 px-4 py-2.5 text-[15px] text-amber-200/80"
          role="status"
        >
          <Spinner className="h-3.5 w-3.5 text-amber-300/80" />
          {paper.status === 'queued' ? 'This paper is queued for processing.' : 'This paper is still processing.'}
          <button
            type="button"
            className="ml-auto text-[13px] text-amber-300/80 underline-offset-4 hover:text-amber-200 hover:underline"
            onClick={() => void paperQuery.refetch()}
          >
            Refresh status
          </button>
        </div>
      )}

      {paper.status === 'failed' && (
        <div className="space-y-3 border-l-2 border-red-500/50 bg-red-950/15 px-4 py-3">
          <div>
            <p className="text-[15px] font-medium text-red-300/90">Processing failed</p>
            <p className="mt-1 text-[13px] text-red-400/70">
              {paper.error ?? 'The PDF could not be processed.'}
            </p>
          </div>
          {retryError != null && <ErrorBanner error={retryError} compact />}
          <button
            type="button"
            className={btnSecondary}
            onClick={() => void handleRetry()}
            disabled={retrying || !paper.external_id}
          >
            {retrying && <Spinner className="h-3.5 w-3.5" />}
            {retrying ? 'Reprocessing…' : 'Retry processing'}
          </button>
          {!paper.external_id && (
            <p className="text-[13px] text-red-400/70">This paper has no external id to retry with.</p>
          )}
        </div>
      )}

      <div className="border-b border-zinc-900">
        <div role="tablist" aria-label="Paper sections" className="-mb-px flex flex-wrap gap-6">
          {TABS.map(({ id, label }) => {
            const disabled = !ready && (id === 'search' || id === 'ask')
            const active = tab === id
            return (
              <button
                key={id}
                id={`tab-${id}`}
                type="button"
                role="tab"
                aria-selected={active}
                aria-disabled={disabled}
                aria-controls={`panel-${id}`}
                tabIndex={active ? 0 : -1}
                onKeyDown={(event) => handleTabKeyDown(event, id)}
                onClick={() => !disabled && setTab(id)}
                className={`${tabButton} ${active ? tabButtonActive : tabButtonInactive} ${
                  disabled ? 'cursor-not-allowed opacity-40' : ''
                } ${active ? 'after:absolute after:inset-x-0 after:-bottom-px after:h-px after:bg-zinc-300' : ''}`}
              >
                {label}
                {id === 'references' && paper.references != null && paper.references.length > 0 && (
                  <span className="ml-1.5 text-[13px] text-zinc-600">{paper.references.length}</span>
                )}
              </button>
            )
          })}
        </div>
      </div>

      {/* Panels stay mounted so in-progress work (search results, answers)
          survives tab switches; the `hidden` attribute removes inactive
          panels from the accessibility tree without unmounting them. */}
      <div className="pt-2">
        <div
          role="tabpanel"
          id="panel-overview"
          aria-labelledby="tab-overview"
          hidden={tab !== 'overview'}
        >
          <OverviewPanel paper={paper} />
        </div>
        <div
          role="tabpanel"
          id="panel-references"
          aria-labelledby="tab-references"
          hidden={tab !== 'references'}
        >
          <ReferencesPanel paper={paper} />
        </div>
        <div
          role="tabpanel"
          id="panel-search"
          aria-labelledby="tab-search"
          hidden={tab !== 'search'}
        >
          {ready ? (
            <SearchPanel paperId={paper.paper_id} />
          ) : (
            <p className="text-[15px] text-zinc-500">
              Search becomes available once this paper finishes processing.
            </p>
          )}
        </div>
        <div
          role="tabpanel"
          id="panel-ask"
          aria-labelledby="tab-ask"
          hidden={tab !== 'ask'}
        >
          {ready ? (
            <AskPanel paperId={paper.paper_id} paperUrl={url} />
          ) : (
            <p className="text-[15px] text-zinc-500">
              Questions become available once this paper finishes processing.
            </p>
          )}
        </div>
      </div>

      {!ready && tab !== 'overview' && tab !== 'references' && (
        <div className="sr-only" aria-live="polite">
          This tab is unavailable while the paper is not ready.
        </div>
      )}
    </div>
  )
}
