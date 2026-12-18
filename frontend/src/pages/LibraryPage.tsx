import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { useApi } from '../api/context'
import { DeletePaperButton } from '../components/DeletePaperButton'
import { EmptyState } from '../components/EmptyState'
import { ErrorBanner } from '../components/ErrorBanner'
import { StatusBadge } from '../components/StatusBadge'
import { LibrarySkeleton } from '../components/Skeleton'
import { ingestionRefetchInterval } from '../lib/polling'
import { btnPrimary } from '../lib/styles'

function formatDate(iso: string | undefined): string {
  if (!iso) return ''
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return ''
  return date.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
}

export function LibraryPage() {
  const api = useApi()
  const library = useQuery({
    queryKey: ['library'],
    // React Query cancels the read on navigation via this signal.
    queryFn: ({ signal }) => api.listLibrary({ limit: 100 }, signal),
    // Poll only while something can still change; terminal states stop it.
    refetchInterval: (query) => {
      const active = query.state.data?.items.find(
        (item) => ingestionRefetchInterval(item.status) !== false,
      )
      // Always a number while active: `undefined` would disable polling.
      return active ? ingestionRefetchInterval(active.status, query) : false
    },
  })

  if (!library.data) {
    if (library.isError) {
      return (
        <div className="space-y-4">
          <h1 className="text-2xl font-medium tracking-tight text-zinc-100">Your library</h1>
          <ErrorBanner error={library.error} onRetry={() => void library.refetch()} />
        </div>
      )
    }
    return <LibrarySkeleton />
  }

  const items = library.data.items

  return (
    <div className="max-w-3xl space-y-8">
      <div className="space-y-3">
        <h1 className="text-2xl font-medium tracking-tight text-zinc-100">Your library</h1>
        <p className="text-[15px] leading-6 text-zinc-500">
          Papers you have added and processed. Open one to read its abstract, details and
          references, search within it, or ask a cited question.
        </p>
      </div>

      {/* A failed background poll keeps the last good list visible. */}
      {library.isError && (
        <ErrorBanner error={library.error} onRetry={() => void library.refetch()} />
      )}

      {items.length === 0 ? (
        <EmptyState
          title="Your library is empty"
          description="Search arXiv for a paper and add it to your library to get started."
          action={
            <Link to="/" className={btnPrimary}>
              Discover papers
            </Link>
          }
        />
      ) : (
        <ul className="divide-y divide-zinc-900">
          {items.map((item) => (
            <li key={item.paper_id} className="py-4 first:pt-0">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <Link
                  to={`/library/${item.paper_id}`}
                  className="group min-w-0 flex-1"
                >
                  <p className="text-[15px] font-medium leading-snug text-zinc-200 transition-colors group-hover:text-zinc-50">
                    {item.title}
                  </p>
                  <p className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-zinc-600">
                    {item.status === 'ready' && (
                      <>
                        <span>{item.chunk_count ?? 0} chunks</span>
                        <span>{item.references_count ?? 0} references</span>
                      </>
                    )}
                    {item.status === 'failed' && (
                      <span className="text-red-400/80">Processing failed — open to retry</span>
                    )}
                    {(item.status === 'queued' || item.status === 'processing') && (
                      <span>{item.status === 'queued' ? 'Waiting to process…' : 'Processing in progress…'}</span>
                    )}
                    {item.added_at && <span>Added {formatDate(item.added_at)}</span>}
                  </p>
                </Link>
                <div className="flex shrink-0 items-start gap-3">
                  <StatusBadge status={item.status} />
                  <DeletePaperButton paperId={item.paper_id} title={item.title} />
                </div>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
