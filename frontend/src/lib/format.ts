/**
 * Display-only formatting for arbitrary reference values: strings pass
 * through, objects join known fields, and anything else renders safely.
 */
export function formatReference(reference: unknown): string {
  if (typeof reference === 'string') return reference
  if (reference == null) return 'Unformatted reference entry'
  if (typeof reference !== 'object') return String(reference)

  const fields = reference as Record<string, unknown>
  if (typeof fields.raw === 'string') return fields.raw

  const parts: string[] = []
  const authors = Array.isArray(fields.authors)
    ? fields.authors.filter((author): author is string => typeof author === 'string').join(', ')
    : typeof fields.authors === 'string'
      ? fields.authors
      : ''
  if (authors) parts.push(authors)
  if ((typeof fields.year === 'number' || typeof fields.year === 'string') && fields.year) {
    parts.push(`(${fields.year})`)
  }
  if (typeof fields.title === 'string' && fields.title) {
    const title = fields.title.trim()
    parts.push(title.endsWith('.') ? title : `${title}.`)
  }
  if (typeof fields.venue === 'string' && fields.venue) parts.push(`${fields.venue}.`)
  if (typeof fields.doi === 'string' && fields.doi) parts.push(`doi:${fields.doi}`)
  if (parts.length > 0) return parts.join(' ')

  // Fallback: join any primitive values so nothing renders blank.
  const fallback = Object.values(fields)
    .filter((value): value is string | number => typeof value === 'string' || typeof value === 'number')
    .map(String)
    .join(' · ')
  return fallback || 'Unformatted reference entry'
}
