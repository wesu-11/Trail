import { useRef, useState, type FormEvent } from 'react'
import { useApi } from '../../api/context'
import type { SearchResponse } from '../../api/types'
import { isAbortError, usePendingRequest } from '../../lib/usePendingRequest'
import { ElapsedTimer } from '../ElapsedTimer'
import { EmptyState } from '../EmptyState'
import { ErrorBanner } from '../ErrorBanner'
import { Spinner } from '../Spinner'
import { btnPrimary, input } from '../../lib/styles'

type SearchState =
  | { phase: 'idle' }
  | { phase: 'loading'; startedAt: number }
  | { phase: 'error'; error: unknown }
  | { phase: 'done'; response: SearchResponse }

function formatScore(score: number): string {
  return score.toFixed(2)
}

/** Semantic search within a single paper: returns passages, not answers. */
export function SearchPanel({ paperId }: { paperId: string }) {
  const api = useApi()
  const [query, setQuery] = useState('')
  const [state, setState] = useState<SearchState>({ phase: 'idle' })
  // One in-flight search: a newer query aborts the older one, an identical
  // in-flight query is ignored (duplicate submission), and unmount aborts.
  const pending = usePendingRequest()
  const activeQuery = useRef<string | null>(null)

  async function runSearch(rawQuery: string) {
    const trimmed = rawQuery.trim()
    if (!trimmed || activeQuery.current === trimmed) return
    const controller = pending.begin()
    activeQuery.current = trimmed
    setQuery(trimmed)
    setState({ phase: 'loading', startedAt: Date.now() })
    try {
      const response = await api.searchPaper(
        { paper_id: paperId, query: trimmed },
        controller.signal,
      )
      // Stale responses (superseded query or unmounted panel) never
      // overwrite the newer state.
      if (!pending.isCurrent(controller)) return
      setState({ phase: 'done', response })
    } catch (error) {
      if (!pending.isCurrent(controller) || isAbortError(error)) return
      setState({ phase: 'error', error })
    } finally {
      if (pending.isCurrent(controller)) activeQuery.current = null
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault()
    void runSearch(query)
  }

  return (
    <div className="max-w-3xl space-y-6">
      <form onSubmit={handleSubmit} className="flex flex-col gap-2 sm:flex-row" role="search">
        <label htmlFor="paper-search" className="sr-only">
          Search within this paper
        </label>
        <input
          id="paper-search"
          type="search"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search passages — dropout, BLEU, accuracy…"
          className={input}
        />
        <button
          type="submit"
          className={btnPrimary}
          disabled={!query.trim() || state.phase === 'loading'}
        >
          {state.phase === 'loading' && <Spinner className="h-3.5 w-3.5" />}
          Search paper
        </button>
      </form>

      {state.phase === 'loading' && (
        <p className="text-[15px] text-zinc-500" role="status">
          Searching… <ElapsedTimer startedAt={state.startedAt} />
        </p>
      )}

      {state.phase === 'error' && (
        <ErrorBanner error={state.error} onRetry={() => void runSearch(query)} />
      )}

      {state.phase === 'idle' && (
        <EmptyState
          title="Search inside this paper"
          description="Find the exact passages that mention a term, method, or result."
        />
      )}

      {state.phase === 'done' && state.response.results.length === 0 && (
        <EmptyState
          title="No matching passages"
          description="Nothing in this paper matched that query. Try different wording."
        />
      )}

      {state.phase === 'done' && state.response.results.length > 0 && (
        <div className="space-y-3">
          <p className="text-[13px] text-zinc-600">
            {state.response.results.length} passage
            {state.response.results.length === 1 ? '' : 's'} found
          </p>
          <ul className="divide-y divide-zinc-900">
            {state.response.results.map((result) => (
              <li key={result.chunk_id} className="py-4 first:pt-0">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-zinc-600">
                  <span className="font-mono text-zinc-500">score {formatScore(result.score)}</span>
                  <span className="text-zinc-500">{result.section_path ?? 'Section unavailable'}</span>
                  {result.page_start != null && (
                    <span>
                      p. {result.page_start}
                      {result.page_end != null && result.page_end !== result.page_start
                        ? `–${result.page_end}`
                        : ''}
                    </span>
                  )}
                </div>
                <p className="mt-2 break-words text-[15px] leading-6 text-zinc-300">{result.text}</p>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
