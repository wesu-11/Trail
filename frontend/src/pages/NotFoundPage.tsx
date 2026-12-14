import { Link } from 'react-router-dom'
import { btnPrimary } from '../lib/styles'

export function NotFoundPage() {
  return (
    <div className="flex flex-col items-center justify-center py-24 text-center">
      <p className="font-mono text-5xl font-light tracking-tight text-zinc-700">404</p>
      <h1 className="mt-5 text-lg font-medium text-zinc-200">Page not found</h1>
      <p className="mt-1 text-[15px] text-zinc-500">That route does not exist in Trail.</p>
      <Link to="/" className={`${btnPrimary} mt-6`}>
        Back to Discover
      </Link>
    </div>
  )
}
