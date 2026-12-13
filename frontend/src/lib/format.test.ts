import { describe, expect, it } from 'vitest'
import { formatReference } from './format'

describe('formatReference', () => {
  it('passes strings through and joins known object fields', () => {
    expect(formatReference('Bahdanau et al. (2015). ICLR.')).toBe('Bahdanau et al. (2015). ICLR.')

    expect(
      formatReference({
        authors: ['Sutskever, I.', 'Vinyals, O.'],
        year: 2014,
        title: 'Sequence to sequence learning with neural networks',
        venue: 'NeurIPS',
        doi: '10.1000/xyz',
      }),
    ).toBe(
      'Sutskever, I., Vinyals, O. (2014) Sequence to sequence learning with neural networks. NeurIPS. doi:10.1000/xyz',
    )

    expect(formatReference({ raw: 'Raw reference text' })).toBe('Raw reference text')
  })

  it('handles null and unexpected values without throwing', () => {
    expect(formatReference(null)).toBe('Unformatted reference entry')
    expect(formatReference(undefined)).toBe('Unformatted reference entry')
    expect(formatReference(42)).toBe('42')
    expect(formatReference({ title: null, authors: [null, 3] })).toBe('Unformatted reference entry')
    expect(formatReference(['alpha', 2])).toBe('alpha · 2')
  })
})
