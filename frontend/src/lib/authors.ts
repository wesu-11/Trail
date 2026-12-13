/** Flatten any author value into a single display name. */
export function normalizeAuthor(author: unknown): string {
  if (typeof author === 'string') return author.trim()
  if (author === null || typeof author !== 'object') return ''
  const named = author as { name?: unknown; given?: unknown; family?: unknown }
  if (typeof named.name === 'string') return named.name.trim()
  return [named.given, named.family]
    .filter((part): part is string => typeof part === 'string' && part.trim().length > 0)
    .join(' ')
    .trim()
}

/** Normalize a possibly-absent author list, dropping blanks and duplicates. */
export function normalizeAuthors(authors: readonly unknown[] | null | undefined): string[] {
  if (!authors) return []
  const seen = new Set<string>()
  for (const author of authors) {
    const name = normalizeAuthor(author)
    if (name) seen.add(name)
  }
  return [...seen]
}
