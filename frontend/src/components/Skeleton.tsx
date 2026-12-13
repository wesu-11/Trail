export function SkeletonBlock({ className = '' }: { className?: string }) {
  return <div className={`animate-pulse rounded bg-zinc-800/50 ${className}`} aria-hidden="true" />
}

export function DiscoverSkeleton() {
  return (
    <div className="max-w-3xl space-y-5" aria-label="Loading results" role="status">
      {[0, 1, 2].map((i) => (
        <div key={i} className="space-y-2.5 border-t border-zinc-900 pt-5">
          <SkeletonBlock className="h-4 w-3/4" />
          <SkeletonBlock className="h-3 w-1/3" />
          <SkeletonBlock className="h-3 w-full" />
          <SkeletonBlock className="h-3 w-5/6" />
        </div>
      ))}
      <span className="sr-only">Searching arXiv…</span>
    </div>
  )
}

export function LibrarySkeleton() {
  return (
    <div className="max-w-3xl space-y-4" aria-label="Loading library" role="status">
      {[0, 1].map((i) => (
        <div key={i} className="space-y-2 border-t border-zinc-900 pt-4">
          <SkeletonBlock className="h-4 w-2/3" />
          <SkeletonBlock className="h-3 w-1/3" />
        </div>
      ))}
      <span className="sr-only">Loading your library…</span>
    </div>
  )
}

export function PaperSkeleton() {
  return (
    <div className="space-y-6" aria-label="Loading paper" role="status">
      <SkeletonBlock className="h-7 w-3/4" />
      <SkeletonBlock className="h-3.5 w-1/2" />
      <div className="space-y-3">
        <SkeletonBlock className="h-3.5 w-full" />
        <SkeletonBlock className="h-3.5 w-full" />
        <SkeletonBlock className="h-3.5 w-2/3" />
      </div>
      <span className="sr-only">Loading paper…</span>
    </div>
  )
}
