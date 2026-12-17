import { useRef, useState, type FormEvent } from 'react'
import { useApi } from '../../api/context'
import type { AskResponse } from '../../api/types'
import { isAbortError, usePendingRequest } from '../../lib/usePendingRequest'
import { AnswerView } from '../AnswerView'
import { ElapsedTimer } from '../ElapsedTimer'
import { EmptyState } from '../EmptyState'
import { ErrorBanner } from '../ErrorBanner'
import { Spinner } from '../Spinner'
import { btnPrimary, btnSecondary, input } from '../../lib/styles'

type AskState =
  | { phase: 'idle' }
  | { phase: 'loading'; startedAt: number }
  | { phase: 'error'; error: unknown }
  | { phase: 'done'; response: AskResponse }

const SUGGESTED_QUESTIONS = ['Summarize the abstract.', 'What results are reported?']

/**
 * Single-paper Q&A: one question, one synchronous answer with verified
 * citations. There is intentionally no chat history in the first version.
 */
export function AskPanel({ paperId, paperUrl }: { paperId: string; paperUrl?: string | null }) {
  const api = useApi()
  const [question, setQuestion] = useState('')
  const [state, setState] = useState<AskState>({ phase: 'idle' })
  // One in-flight question: a new one aborts the old request, repeating the
  // in-flight question is ignored, and unmount aborts so late responses
  // cannot update an unmounted panel.
  const pending = usePendingRequest()
  const activeQuestion = useRef<string | null>(null)

  async function submit(rawQuestion: string) {
    const trimmed = rawQuestion.trim()
    if (!trimmed || activeQuestion.current === trimmed) return
    const controller = pending.begin()
    activeQuestion.current = trimmed
    setQuestion(trimmed)
    setState({ phase: 'loading', startedAt: Date.now() })
    try {
      const response = await api.ask(
        { paper_id: paperId, question: trimmed },
        controller.signal,
      )
      if (!pending.isCurrent(controller)) return
      setState({ phase: 'done', response })
    } catch (error) {
      if (!pending.isCurrent(controller) || isAbortError(error)) return
      setState({ phase: 'error', error })
    } finally {
      if (pending.isCurrent(controller)) activeQuestion.current = null
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault()
    void submit(question)
  }

  return (
    <div className="max-w-3xl space-y-6">
      <form onSubmit={handleSubmit} className="space-y-2.5">
        <label htmlFor="ask-question" className="text-[15px] font-medium text-zinc-300">
          Ask a question about this paper
        </label>
        <textarea
          id="ask-question"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          rows={3}
          placeholder="e.g. What dropout rate was used? What are the main results?"
          className={`${input} resize-y`}
        />
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="submit"
            className={btnPrimary}
            disabled={!question.trim() || state.phase === 'loading'}
          >
            {state.phase === 'loading' && <Spinner className="h-3.5 w-3.5" />}
            Ask
          </button>
          {state.phase === 'done' && (
            <button
              type="button"
              className={btnSecondary}
              onClick={() => {
                setState({ phase: 'idle' })
                setQuestion('')
              }}
            >
              New question
            </button>
          )}
        </div>
      </form>

      {state.phase === 'idle' && (
        <div className="space-y-4">
          <EmptyState
            title="Ask anything about this paper"
            description="Trail retrieves the relevant passages, answers from them only, and links every claim to its quoted source."
          />
          <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-2">
            <span className="text-[13px] text-zinc-600">Try</span>
            {SUGGESTED_QUESTIONS.map((suggestion) => (
              <button
                key={suggestion}
                type="button"
                className="text-[13px] text-zinc-500 underline-offset-4 transition-colors hover:text-zinc-300 hover:underline"
                onClick={() => void submit(suggestion)}
              >
                {suggestion}
              </button>
            ))}
          </div>
        </div>
      )}

      {state.phase === 'loading' && (
        <div className="border-t border-zinc-900 py-6" role="status">
          <div className="flex items-center gap-2 text-[15px] text-zinc-400">
            <Spinner className="h-4 w-4 text-indigo-300/80" />
            <span>
              Retrieving passages and generating an answer…{' '}
              <ElapsedTimer startedAt={state.startedAt} className="text-zinc-600" />
            </span>
          </div>
          <p className="mt-1.5 text-[13px] text-zinc-600">
            Answers are not streamed — this usually takes a few seconds.
          </p>
        </div>
      )}

      {state.phase === 'error' && (
        <ErrorBanner error={state.error} onRetry={() => void submit(question)} />
      )}

      {state.phase === 'done' && <AnswerView response={state.response} paperUrl={paperUrl} />}
    </div>
  )
}
