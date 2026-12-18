import { lazy, Suspense } from 'react'
import { Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { LibrarySkeleton, PaperSkeleton } from './components/Skeleton'
import { DiscoverPage } from './pages/DiscoverPage'
import { NotFoundPage } from './pages/NotFoundPage'

// The landing page stays eager; library/detail pages (and the Ask/Search
// panels they pull in) load on first navigation as separate chunks.
const LibraryPage = lazy(() =>
  import('./pages/LibraryPage').then((module) => ({ default: module.LibraryPage })),
)
const PaperPage = lazy(() =>
  import('./pages/PaperPage').then((module) => ({ default: module.PaperPage })),
)

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<DiscoverPage />} />
        <Route
          path="/library"
          element={
            <Suspense fallback={<LibrarySkeleton />}>
              <LibraryPage />
            </Suspense>
          }
        />
        <Route
          path="/library/:paperId"
          element={
            <Suspense fallback={<PaperSkeleton />}>
              <PaperPage />
            </Suspense>
          }
        />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  )
}
