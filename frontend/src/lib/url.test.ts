import { describe, expect, it } from 'vitest'
import { safeExternalUrl } from './url'

describe('safeExternalUrl', () => {
  it('accepts absolute http and https URLs', () => {
    expect(safeExternalUrl('https://arxiv.org/abs/2401.00001')).toBe(
      'https://arxiv.org/abs/2401.00001',
    )
    expect(safeExternalUrl('http://localhost:8000/api')).toBe('http://localhost:8000/api')
  })

  it('rejects dangerous or non-http schemes', () => {
    expect(safeExternalUrl('javascript:alert(1)')).toBeNull()
    expect(safeExternalUrl('JavaScript:alert(1)')).toBeNull()
    expect(safeExternalUrl('data:text/html,<script>alert(1)</script>')).toBeNull()
    expect(safeExternalUrl('vbscript:msgbox(1)')).toBeNull()
    expect(safeExternalUrl('file:///etc/passwd')).toBeNull()
  })

  it('rejects relative, malformed, empty or missing values', () => {
    expect(safeExternalUrl('/library/paper')).toBeNull()
    expect(safeExternalUrl('not a url')).toBeNull()
    expect(safeExternalUrl('')).toBeNull()
    expect(safeExternalUrl(null)).toBeNull()
    expect(safeExternalUrl(undefined)).toBeNull()
  })

  it('trims surrounding whitespace before validating', () => {
    expect(safeExternalUrl('  https://arxiv.org/abs/2401.00001  ')).toBe(
      'https://arxiv.org/abs/2401.00001',
    )
  })
})
