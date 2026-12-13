import { render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ResearchBackground } from './ResearchBackground'

/** jsdom has no canvas implementation; stub just the 2D context methods we use. */
function stubCanvasContext() {
  const gradient = { addColorStop: vi.fn() }
  const context = {
    setTransform: vi.fn(),
    clearRect: vi.fn(),
    beginPath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    stroke: vi.fn(),
    arc: vi.fn(),
    fill: vi.fn(),
    createLinearGradient: vi.fn(() => gradient),
    strokeStyle: '',
    fillStyle: '',
    lineWidth: 1,
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(
    context as unknown as CanvasRenderingContext2D,
  )
  return context
}

function setReducedMotion(reduce: boolean) {
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: reduce && query.includes('prefers-reduced-motion'),
    media: query,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }))
}

describe('ResearchBackground', () => {
  beforeEach(() => {
    stubCanvasContext()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('renders a decorative canvas', () => {
    setReducedMotion(false)
    render(<ResearchBackground intensity="full" />)
    expect(screen.getByTestId('research-background')).toBeInTheDocument()
  })

  it('draws one static frame and starts no animation loop with reduced motion', () => {
    setReducedMotion(true)
    const raf = vi.spyOn(window, 'requestAnimationFrame')
    const context = stubCanvasContext()

    render(<ResearchBackground intensity="subtle" />)

    expect(raf).not.toHaveBeenCalled()
    expect(context.clearRect).toHaveBeenCalled()
    expect(context.stroke).toHaveBeenCalled()
  })

  it('animates with requestAnimationFrame when motion is allowed, and stops on unmount', () => {
    setReducedMotion(false)
    const raf = vi.spyOn(window, 'requestAnimationFrame')
    const cancel = vi.spyOn(window, 'cancelAnimationFrame')

    const { unmount } = render(<ResearchBackground intensity="full" />)
    expect(raf).toHaveBeenCalled()

    unmount()
    expect(cancel).toHaveBeenCalled()
  })
})
