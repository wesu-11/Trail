import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'

afterEach(() => {
  cleanup()
  localStorage.clear()
})

// jsdom does not implement scrollIntoView; citations scroll to evidence cards.
Element.prototype.scrollIntoView = vi.fn()
