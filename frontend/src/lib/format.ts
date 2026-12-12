import type { Reference } from '../api/types'

/** Display-only formatting: strings pass through, objects join known fields. */
export function formatReference(reference: Reference): string {
  if (typeof reference === 'string') return reference
  if (typeof reference.raw === 'string') return reference.raw

  const parts: string[] = []
  const authors = Array.isArray(reference.authors)
    ? reference.authors.join(', ')
    : reference.authors
  if (authors) parts.push(authors)
  if (reference.year) parts.push(`(${reference.year})`)
  if (reference.title) {
    const title = reference.title.trim()
    parts.push(title.endsWith('.') ? title : `${title}.`)
  }
  if (reference.venue) parts.push(`${reference.venue}.`)
  if (reference.doi) parts.push(`doi:${reference.doi}`)
  if (parts.length > 0) return parts.join(' ')

  // Fallback: join any primitive values so nothing renders blank.
  const fallback = Object.values(reference)
    .filter((value): value is string | number => typeof value === 'string' || typeof value === 'number')
    .map(String)
    .join(' · ')
  return fallback || 'Unformatted reference entry'
}
