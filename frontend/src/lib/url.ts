/**
 * External links (arXiv pages, PDFs, reference URLs) come from the API or from
 * extracted PDF text, so they are untrusted. Only absolute http(s) URLs are
 * ever rendered as links; anything else (javascript:, data:, relative paths,
 * garbage) is rejected.
 */
export function safeExternalUrl(value: string | null | undefined): string | null {
  if (!value) return null
  let parsed: URL
  try {
    parsed = new URL(value.trim())
  } catch {
    return null
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null
  if (!parsed.hostname) return null
  return parsed.toString()
}
