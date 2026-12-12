import { useInfiniteQuery, useQueryClient } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { addLibraryPaperWithRetry } from '../api/addPaper'
import { useApi } from '../api/context'
import { useApiMode } from '../api/mode'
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
}: {
  item: DiscoveryItem
  state?: AddCardState
  onAdd: (item: DiscoveryItem) => void
}) {
  if (!state) {
    return (
      <button
        type="button"
        className="text-xs font-medium text-zinc-400 transition-colors hover:text-zinc-100"
        onClick={() => onAdd(item)}
      >
        Add to library
      </button>
    )
  }

  if (state.phase === 'processing') {
    return (
      <div className="flex items-center gap-2 text-xs text-amber-200/90" role="status">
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
        <p className="text-xs text-red-300/90">
          Processing failed{result.error ? ` — ${result.error}` : ''}
        </p>
        <button
          type="button"
          className="text-xs font-medium text-zinc-400 transition-colors hover:text-zinc-100"
          onClick={() => onAdd(item)}
        >
          Retry processing
        </button>
      </div>
    )
  }

  return (
    <div className="flex flex-col items-end gap-1 text-right" role="status">
      <p className="text-xs text-emerald-300/90">
        In library · {result.chunk_count ?? 0} chunks · {result.references_count ?? 0} refs
        {result.processing_time_ms != null && <> · {formatProcessingTime(result.processing_time_ms)}</>}
        {result.reused && <> · already processed</>}
      </p>
      <Link
        to={`/library/${result.paper_id}`}
        className="text-xs font-medium text-zinc-400 transition-colors hover:text-zinc-100"
      >
        Open paper →
      </Link>
    </div>
  )
}

export function DiscoverPage() {
  const api = useApi()
  const mode = useApiMode()
  const queryClient = useQueryClient()
  const [draft, setDraft] = useState('')
  const [submitted, setSubmitted] = useState<string | null>(null)
  const [addStates, setAddStates] = useState<Record<string, AddCardState>>({})

  const discovery = useInfiniteQuery({
    queryKey: ['discovery', mode, submitted],
    enabled: submitted !== null,
    initialPageParam: 0,
    queryFn: ({ pageParam }) =>
      api.discovery({ q: submitted as string, limit: PAGE_SIZE, offset: pageParam }),
    getNextPageParam: (lastPage, allPages) => {
      const fetched = allPages.reduce((total, page) => total + page.items.length, 0)
      return lastPage.items.length === PAGE_SIZE ? fetched : undefined
    },
  })

  function runSearch(query: string) {
    const trimmed = query.trim()
    if (!trimmed) return
    setDraft(trimmed)
    setSubmitted(trimmed)
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault()
    runSearch(draft)
  }

  async function handleAdd(item: DiscoveryItem) {
    const startedAt = Date.now()
    setAddStates((prev) => ({ ...prev, [item.external_id]: { phase: 'processing', startedAt } }))
    try {
      const result = await addLibraryPaperWithRetry(api, item.external_id, {
        onProcessingConflict: () =>
          setAddStates((prev) => ({
            ...prev,
            [item.external_id]: {
              phase: 'processing',
              startedAt,
              note: 'already processing — waiting…',
            },
          })),
      })
      setAddStates((prev) => ({ ...prev, [item.external_id]: { phase: 'settled', result } }))
      if (result.status === 'ready') {
        void queryClient.invalidateQueries({ queryKey: ['library'] })
      }
    } catch (error) {
      setAddStates((prev) => ({ ...prev, [item.external_id]: { phase: 'error', error } }))
    }
  }

  const items = discovery.data?.pages.flatMap((page) => page.items) ?? []
  const isLoading = submitted !== null && discovery.isPending
  const showError = submitted !== null && discovery.isError
  const showEmpty = submitted !== null && !discovery.isPending && !discovery.isError && items.length === 0

  return (
    <div className="space-y-10">
      <section className="space-y-6">
        <div className="max-w-2xl space-y-3">
          <h1 className="text-2xl font-medium tracking-tight text-zinc-100 sm:text-[1.75rem]">
            Discover research papers
          </h1>
          <p className="text-sm leading-6 text-zinc-500">
            Search arXiv by topic, inspect the metadata, then add a paper to your library. Trail
            processes it locally so you can search within it and ask cited questions.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="flex max-w-2xl flex-col gap-2 sm:flex-row" role="search">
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

        {!submitted && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <span className={eyebrow}>Try</span>
            {SUGGESTIONS.map((suggestion) => (
              <button
                key={suggestion}
                type="button"
                className="text-xs text-zinc-500 underline-offset-4 transition-colors hover:text-zinc-300 hover:underline"
                onClick={() => runSearch(suggestion)}
              >
                {suggestion}
              </button>
            ))}
          </div>
        )}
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
            <p className="text-xs text-zinc-500">
              {items.length} result{items.length === 1 ? '' : 's'} for “{submitted}”
            </p>
            <p className="text-[11px] text-zinc-600">
              {mode === 'mock'
                ? 'Demo corpus · local mock data, not live arXiv results'
                : 'Live arXiv results via the Trail API'}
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
                    <p className="mt-1 text-xs text-zinc-500">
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
                      <p className="mt-2 line-clamp-2 text-sm leading-6 text-zinc-500">
                        {item.abstract}
                      </p>
                    )}
                  </div>
                  <div className="shrink-0 sm:pt-0.5">
                    <AddControl
                      item={item}
                      state={addStates[item.external_id]}
                      onAdd={(target) => void handleAdd(target)}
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
