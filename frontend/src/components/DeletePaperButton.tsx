import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { useApi } from '../api/context'
import { btnSmall } from '../lib/styles'
import { ErrorBanner } from './ErrorBanner'

/**
 * Delete control for one library paper. Shows an inline confirmation
 * (never deletes on the first click); on confirmation the backend deletes
 * only the current session's copy, the library cache is updated
 * immediately, and failures surface as an error banner. ``onDeleted``
 * lets hosts such as the paper page navigate away afterwards.
 */
export function DeletePaperButton({
  paperId,
  title,
  onDeleted,
}: {
  paperId: string
  title: string
  onDeleted?: () => void
}) {
  const api = useApi()
  const queryClient = useQueryClient()
  const [confirming, setConfirming] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const mounted = useRef(true)
  // Ref, not state: two clicks in the same tick see the same `deleting`
  // value, but the ref flips synchronously and prevents a double DELETE.
  const deletingRef = useRef(false)

  useEffect(
    () => () => {
      mounted.current = false
    },
    [],
  )

  async function handleConfirm() {
    if (deletingRef.current) return
    deletingRef.current = true
    setDeleting(true)
    setError(null)
    try {
      // The delete itself is intentionally not aborted on unmount: it is a
      // mutation whose server outcome must be reflected in the library cache.
      await api.deleteLibraryPaper(paperId)
      queryClient.removeQueries({ queryKey: ['paper', paperId] })
      await queryClient.invalidateQueries({ queryKey: ['library'] })
      onDeleted?.()
    } catch (err) {
      if (mounted.current) {
        setError(err)
        setConfirming(false)
      }
    } finally {
      deletingRef.current = false
      if (mounted.current) setDeleting(false)
    }
  }

  if (confirming) {
    return (
      <div role="alertdialog" aria-label={`Delete ${title}?`} className="space-y-2">
        <p className="text-[13px] text-red-300/90">
          Delete “{title}” permanently? This removes the paper, its extracted text and
          answers from your library. This cannot be undone.
        </p>
        <div className="flex items-center gap-2">
          <button
            type="button"
            className={btnSmall}
            disabled={deleting}
            onClick={() => setConfirming(false)}
          >
            Cancel
          </button>
          <button
            type="button"
            className={`${btnSmall} border-red-500/60 text-red-300 hover:border-red-400 hover:text-red-200`}
            disabled={deleting}
            onClick={() => void handleConfirm()}
          >
            {deleting ? 'Deleting…' : 'Delete paper'}
          </button>
        </div>
      </div>
    )
  }

  return (
    <span className="inline-flex flex-col items-end gap-2">
      {error != null && (
        <span className="w-64 max-w-full">
          <ErrorBanner error={error} compact />
        </span>
      )}
      <button
        type="button"
        aria-label={`Delete ${title}`}
        className={`${btnSmall} text-red-300/80 hover:border-red-500/50 hover:text-red-200`}
        onClick={() => {
          setError(null)
          setConfirming(true)
        }}
      >
        Delete
      </button>
    </span>
  )
}
