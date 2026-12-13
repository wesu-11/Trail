import { Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { DiscoverPage } from './pages/DiscoverPage'
import { LibraryPage } from './pages/LibraryPage'
import { NotFoundPage } from './pages/NotFoundPage'
import { PaperPage } from './pages/PaperPage'

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<DiscoverPage />} />
        <Route path="/library" element={<LibraryPage />} />
        <Route path="/library/:paperId" element={<PaperPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  )
}
