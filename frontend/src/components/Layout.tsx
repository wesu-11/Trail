import { useQuery } from '@tanstack/react-query'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { useApi } from '../api/context'
import { ResearchBackground } from './ResearchBackground'

function TrailMark() {
  return (
    <svg viewBox="0 0 32 32" className="h-6 w-6" aria-hidden="true">
      <path
        d="M4 24c5-1 7-5 9-9s4-8 9-9"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        className="text-indigo-300/90"
      />
      <circle cx="23" cy="6" r="2.5" className="fill-indigo-300/90" />
      <circle cx="5" cy="25" r="1.75" className="fill-zinc-500" />
    </svg>
  )
}

function HealthIndicator() {
  const api = useApi()
  const health = useQuery({
    queryKey: ['health'],
    queryFn: () => api.health(),
    retry: false,
    refetchInterval: 60_000,
  })

  const ok = health.data?.status === 'ok'
  const failed = health.isError
  const color = ok ? 'bg-emerald-300/60' : failed ? 'bg-red-400/60' : 'bg-zinc-600'
  const text = ok ? 'text-zinc-500' : failed ? 'text-red-300/70' : 'text-zinc-600'
  const label = ok ? 'API reachable' : failed ? 'API unreachable' : 'Checking API…'

  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border border-zinc-800/60 bg-zinc-950/30 px-2.5 py-1 text-[11px] tracking-wide ${text}`}
      title={label}
      aria-label={label}
      role="status"
      data-testid="health-indicator"
    >
      <span
        className={`h-1 w-1 rounded-full ${color} ${health.isFetching ? 'animate-pulse' : ''}`}
        aria-hidden="true"
      />
      <span className="hidden sm:inline">{label}</span>
    </span>
  )
}

const navLinkClass = ({ isActive }: { isActive: boolean }) =>
  `text-[15px] font-medium transition-colors ${isActive ? 'text-zinc-100' : 'text-zinc-500 hover:text-zinc-300'}`

export function Layout() {
  const location = useLocation()
  // Prominent on Discover; subdued behind content-heavy pages.
  const intensity = location.pathname === '/' ? 'full' : 'subtle'

  return (
    <div className="flex min-h-screen flex-col">
      <ResearchBackground intensity={intensity} />

      <header className="sticky top-0 z-10 border-b border-zinc-900/80 bg-[#08080a]/80 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-5xl items-center justify-between gap-4 px-5">
          <div className="flex items-center gap-7">
            <NavLink to="/" className="flex items-center gap-2 text-zinc-100">
              <TrailMark />
              <span className="text-[15px] font-medium tracking-tight">Trail</span>
            </NavLink>
            <nav aria-label="Main" className="flex items-center gap-5">
              <NavLink to="/" end className={navLinkClass}>
                Discover
              </NavLink>
              <NavLink to="/library" className={navLinkClass}>
                Library
              </NavLink>
            </nav>
          </div>
          <div className="flex items-center gap-4">
            <HealthIndicator />
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-5xl flex-1 px-5 py-10 sm:py-14">
        <Outlet />
      </main>
    </div>
  )
}
