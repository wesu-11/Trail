import { describe, expect, it } from 'vitest'
import { getApi } from './client'

describe('getApi', () => {
  it('returns one shared client instance', () => {
    expect(getApi()).toBe(getApi())
  })

  it('exposes the TrailApi surface', () => {
    const api = getApi()
    for (const method of [
      'health',
      'discovery',
      'addLibraryPaper',
      'getIngestionJob',
      'retryLibraryPaper',
      'listLibrary',
      'getPaper',
      'deleteLibraryPaper',
      'searchPaper',
      'ask',
      'getAnswer',
    ] as const) {
      expect(typeof api[method]).toBe('function')
    }
  })
})
