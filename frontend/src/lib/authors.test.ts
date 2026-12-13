import { describe, expect, it } from 'vitest'
import { normalizeAuthor, normalizeAuthors } from './authors'

describe('normalizeAuthor', () => {
  it('passes strings through, trimmed', () => {
    expect(normalizeAuthor('  Ashish Vaswani ')).toBe('Ashish Vaswani')
  })

  it('reads name objects', () => {
    expect(normalizeAuthor({ name: 'Noam Shazeer' })).toBe('Noam Shazeer')
  })

  it('joins given and family names', () => {
    expect(normalizeAuthor({ given: 'Niki', family: 'Parmar' })).toBe('Niki Parmar')
    expect(normalizeAuthor({ family: 'Parmar' })).toBe('Parmar')
    expect(normalizeAuthor({ given: 'Niki' })).toBe('Niki')
  })
})

describe('normalizeAuthors', () => {
  it('normalizes mixed shapes in order', () => {
    expect(
      normalizeAuthors(['Ada Lovelace', { name: 'Alan Turing' }, { given: 'Grace', family: 'Hopper' }]),
    ).toEqual(['Ada Lovelace', 'Alan Turing', 'Grace Hopper'])
  })

  it('drops blanks and duplicates', () => {
    expect(normalizeAuthors(['Ada', '  ', { name: '' }, 'Ada', { given: '', family: '' }])).toEqual([
      'Ada',
    ])
  })

  it('handles missing or empty lists', () => {
    expect(normalizeAuthors(undefined)).toEqual([])
    expect(normalizeAuthors(null)).toEqual([])
    expect(normalizeAuthors([])).toEqual([])
  })

  it('ignores null and non-object author values', () => {
    expect(normalizeAuthor(null)).toBe('')
    expect(normalizeAuthor(undefined)).toBe('')
    expect(normalizeAuthor(42)).toBe('')
    expect(normalizeAuthor({ given: null, family: 7 })).toBe('')
    expect(normalizeAuthors([null, undefined, 42, { name: 'Ada' }, 'Grace'])).toEqual([
      'Ada',
      'Grace',
    ])
  })
})
