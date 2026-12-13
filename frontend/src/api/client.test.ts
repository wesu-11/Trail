import { describe, expect, it } from 'vitest'
import { getApi } from './client'

describe('getApi', () => {
  it('returns the same client instance for the same mode', () => {
    expect(getApi('mock')).toBe(getApi('mock'))
    expect(getApi('real')).toBe(getApi('real'))
  })

  it('preserves mock state when switching to real and back', async () => {
    const mock = getApi('mock')
    const added = await mock.addLibraryPaper('1706.03762')

    // Switch away and back: the mock instance (and its in-memory library) must survive.
    getApi('real')
    const mockAgain = getApi('mock')

    expect(mockAgain).toBe(mock)
    const library = await mockAgain.listLibrary()
    expect(library.items.map((item) => item.paper_id)).toContain(added.paper_id)
  })
})
