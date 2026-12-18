import { useInfiniteQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { addLibraryPaperWithRetry, waitForIngestion } from '../api/addPaper'
import { useApi } from '../api/context'
import type { AddPaperResponse, DiscoveryItem } from '../api/types'
import { DiscoverSkeleton } from '../components/Skeleton'
import { ElapsedTimer } from '../components/ElapsedTimer'
import { EmptyState } from '../components/EmptyState'
import { ErrorBanner } from '../components/ErrorBanner'
import { Spinner } from '../components/Spinner'
import { normalizeAuthors } from '../lib/authors'
import { safeExternalUrl } from '../lib/url'
import { btnPrimary, btnSecondary, eyebrow, input } from '../lib/styles'

const SUGGESTIONS = ['RAG', 'attention', 'computer vision', 'reinforcement learning']
const PAGE_SIZE = 10

type AddCardState =
  | { phase: 'processing'; startedAt: number; note?: string }
  | { phase: 'settled'; result: AddPaperResponse }
  | { phase: 'error'; error: unknown }

function formatProcessingTime(ms: number | undefined): string {
  if (ms == null) return ''
  return `${(ms / 1000).toFixed(1)}s`
}

function AddControl({
  item,
  state,
  onAdd,
  onRetry,
}: {
  item: DiscoveryItem
  state?: AddCardState
  onAdd: (item: DiscoveryItem) => void
  onRetry: (item: DiscoveryItem, paperId: string) => void
}) {
  if (!state) {
    return (
      <button
        type="button"
        className="text-[13px] font-medium text-zinc-400 transition-colors hover:text-zinc-100"
        onClick={() => onAdd(item)}
      >
        Add to library
      </button>
    )
  }

  if (state.phase === 'processing') {
    return (
      <div className="flex items-center gap-2 text-[13px] text-amber-200/80" role="status">
        <Spinner className="h-3.5 w-3.5 text-amber-300/80" />
        <span>
          Processing… <ElapsedTimer startedAt={state.startedAt} />
        </span>
        {state.note && <span className="hidden text-amber-400/70 sm:inline">{state.note}</span>}
      </div>
    )
  }

  if (state.phase === 'error') {
    return (
      <div className="w-full max-w-md">
        <ErrorBanner error={state.error} compact onRetry={() => onAdd(item)} />
      </div>
    )
  }

  const { result } = state
  if (result.status === 'failed') {
    return (
      <div className="space-y-2 text-right">
        <p className="text-[13px] text-red-300/80">
          Processing failed{result.error ? ` — ${result.error}` : ''}
        </p>
        <button
          type="button"
          className="text-[13px] font-medium text-zinc-400 transition-colors hover:text-zinc-100"
          onClick={() => onRetry(item, result.paper_id)}
        >
          Retry processing
        </button>
      </div>
    )
  }

  return (
    <div className="flex flex-col items-end gap-1 text-right" role="status">
      <p className="text-[13px] text-emerald-300/70">
        In library · {result.chunk_count ?? 0} chunks · {result.references_count ?? 0} refs
        {result.processing_time_ms != null && <> · {formatProcessingTime(result.processing_time_ms)}</>}
        {result.reused && <> · already processed</>}
      </p>
      <Link
        to={`/library/${result.paper_id}`}
        className="text-[13px] font-medium text-zinc-400 transition-colors hover:text-zinc-100"
      >
        Open paper →
      </Link>
    </div>
  )
}

/**
 * Search box with its own draft state: typing re-renders only this form, not
 * the result list or the per-card add states below it.
 */
function DiscoverySearchForm({
  onSearch,
  showSuggestions,
}: {
  onSearch: (query: string) => void
  showSuggestions: boolean
}) {
  const [draft, setDraft] = useState('')

  function submit(event: FormEvent) {
    event.preventDefault()
    const trimmed = draft.trim()
    if (trimmed) onSearch(trimmed)
  }

  return (
    <>
      <form
        onSubmit={submit}
        className="flex max-w-2xl flex-col gap-2 sm:flex-row"
        role="search"
      >
        <label htmlFor="discovery-query" className="sr-only">
          Search arXiv
        </label>
        <input
          id="discovery-query"
          type="search"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          placeholder="Search arXiv — RAG, transformers, computer vision…"
          className={input}
        />
        <button type="submit" className={btnPrimary} disabled={!draft.trim()}>
          Search
        </button>
      </form>

      {showSuggestions && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <span className={eyebrow}>Try</span>
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              className="text-[13px] text-zinc-500 underline-offset-4 transition-colors hover:text-zinc-300 hover:underline"
              onClick={() => {
                setDraft(suggestion)
                onSearch(suggestion)
              }}
            >
              {suggestion}
            </button>
          ))}
        </div>
      )}
    </>
  )
}

export function DiscoverPage() {
  const api = useApi()
  const queryClient = useQueryClient()
  const [submitted, setSubmitted] = useState<string | null>(null)
  const [addStates, setAddStates] = useState<Record<string, AddCardState>>({})
  const mounted = useRef(true)
  const addControllers = useRef(new Map<string, AbortController>())

  useEffect(() => {
    const controllers = addControllers.current
    mounted.current = true
    return () => {
      mounted.current = false
      for (const controller of controllers.values()) controller.abort()
      controllers.clear()
    }
  }, [])

  const discovery = useInfiniteQuery({
    queryKey: ['discovery', submitted],
    enabled: submitted !== null,
    initialPageParam: 0,
    queryFn: ({ pageParam, signal }) =>
      api.discovery(
        { q: submitted as string, limit: PAGE_SIZE, offset: pageParam },
        signal,
      ),
    getNextPageParam: (lastPage, allPages) => {
      const fetched = allPages.reduce((total, page) => total + page.items.length, 0)
      return lastPage.items.length === PAGE_SIZE ? fetched : undefined
    },
  })

  const items = useMemo(
    () => discovery.data?.pages.flatMap((page) => page.items) ?? [],
    [discovery.data],
  )

  function runSearch(query: string) {
    const trimmed = query.trim()
    if (!trimmed) return
    setSubmitted(trimmed)
  }

  /**
   * One add/retry per card at a time.  The controller map is the synchronous
   * guard: a rapid double click cannot start two POSTs for the same paper.
   */
  async function runAdd(
    externalId: string,
    startedAt: number,
    start: (signal: AbortSignal) => Promise<AddPaperResponse>,
  ) {
    if (addControllers.current.has(externalId)) return
    const controller = new AbortController()
    addControllers.current.set(externalId, controller)
    setAddStates((prev) => ({
      ...prev,
      [externalId]: { phase: 'processing', startedAt },
    }))
    try {
      const result = await start(controller.signal)
      if (!mounted.current) return
      setAddStates((prev) => ({
        ...prev,
        [externalId]: { phase: 'settled', result },
      }))
      // Ready or failed, the paper row changed: refresh the library list.
      void queryClient.invalidateQueries({ queryKey: ['library'] })
    } catch (error) {
      if (!mounted.current || controller.signal.aborted) return
      setAddStates((prev) => ({
        ...prev,
        [externalId]: { phase: 'error', error },
      }))
    } finally {
      if (addControllers.current.get(externalId) === controller) {
        addControllers.current.delete(externalId)
      }
    }
  }

  function handleAdd(item: DiscoveryItem) {
    const startedAt = Date.now()
    return runAdd(item.external_id, startedAt, (signal) =>
      addLibraryPaperWithRetry(api, item.external_id, {
        signal,
        onProcessingConflict: () => {
          if (!mounted.current) return
          setAddStates((prev) => ({
            ...prev,
            [item.external_id]: {
              phase: 'processing',
              startedAt,
              note: 'already processing — waiting…',
            },
          }))
        },
      }),
    )
  }

  function handleRetry(item: DiscoveryItem, paperId: string) {
    const startedAt = Date.now()
    return runAdd(item.external_id, startedAt, async (signal) => {
      const accepted = await api.retryLibraryPaper(paperId, signal)
      return waitForIngestion(api, accepted, { signal })
    })
  }

  const isLoading = submitted !== null && discovery.isPending
  const showError = submitted !== null && discovery.isError
  const showEmpty =
    submitted !== null && !discovery.isPending && !discovery.isError && items.length === 0

  return (
    <div className="space-y-10">
      <section className="space-y-6">
        <div className="max-w-2xl space-y-3">
          <h1 className="text-2xl font-medium tracking-tight text-zinc-100 sm:text-[1.75rem]">
            Discover research papers
          </h1>
          <p className="text-[15px] leading-6 text-zinc-500">
            Search arXiv by topic, inspect the metadata, then add a paper to your library. Trail
            processes it locally so you can search within it and ask cited questions.
          </p>
        </div>

        <DiscoverySearchForm onSearch={runSearch} showSuggestions={!submitted} />
      </section>

      {isLoading && <DiscoverSkeleton />}

      {showError && <ErrorBanner error={discovery.error} onRetry={() => void discovery.refetch()} />}

      {showEmpty && (
        <EmptyState
          title={`No papers found for “${submitted}”`}
          description="Try a broader topic, an author name, or an arXiv id like 1706.03762."
          action={
            <button type="button" className={btnSecondary} onClick={() => setSubmitted(null)}>
              Clear search
            </button>
          }
        />
      )}

      {items.length > 0 && (
        <div className="max-w-3xl space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-[13px] text-zinc-500">
              {items.length} result{items.length === 1 ? '' : 's'} for “{submitted}”
            </p>
            <p className="text-xs text-zinc-600">
              Live arXiv results via the Trail API
            </p>
          </div>

          <ul className="divide-y divide-zinc-900">
            {items.map((item) => (
              <li key={item.external_id} className="py-5 first:pt-0">
                <article className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between sm:gap-6">
                  <div className="min-w-0 flex-1">
                    {safeExternalUrl(item.url) ? (
                      <a
                        href={safeExternalUrl(item.url) as string}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[15px] font-medium leading-snug text-zinc-100 underline-offset-4 hover:underline"
                      >
                        {item.title}
                      </a>
                    ) : (
                      <span className="text-[15px] font-medium leading-snug text-zinc-100">
                        {item.title}
                      </span>
                    )}
                    <p className="mt-1 text-[13px] text-zinc-500">
                      {(() => {
                        const authors = normalizeAuthors(item.authors)
                        return authors.length > 3
                          ? `${authors.slice(0, 3).join(', ')} et al.`
                          : authors.join(', ') || 'Authors unavailable'
                      })()}
                      {item.published && <span className="text-zinc-600"> · {item.published}</span>}
                      <span className="text-zinc-600"> · arXiv:{item.external_id}</span>
                    </p>
                    {item.abstract && (
                      <p className="mt-2 line-clamp-2 text-[15px] leading-6 text-zinc-500">
                        {item.abstract}
                      </p>
                    )}
                  </div>
                  <div className="shrink-0 sm:pt-0.5">
                    <AddControl
                      item={item}
                      state={addStates[item.external_id]}
                      onAdd={handleAdd}
                      onRetry={handleRetry}
                    />
                  </div>
                </article>
              </li>
            ))}
          </ul>

          {discovery.hasNextPage && (
            <div className="flex justify-start pt-1">
              <button
                type="button"
                className={btnSecondary}
                disabled={discovery.isFetchingNextPage}
                onClick={() => void discovery.fetchNextPage()}
              >
                {discovery.isFetchingNextPage && <Spinner className="h-3.5 w-3.5" />}
                Load more results
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
