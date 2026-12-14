/**
 * Shared Tailwind class strings for a restrained, dark research UI.
 * Hairline borders, flat surfaces, small radii, no glows.
 */

export const card = 'rounded-md border border-zinc-800/80 bg-zinc-950/50 p-4 sm:p-5'

export const input =
  'w-full rounded-md border border-zinc-800 bg-zinc-950/60 px-3.5 py-2.5 text-[15px] text-zinc-100 placeholder-zinc-600 outline-none transition-colors focus:border-zinc-600 focus:bg-zinc-950'

export const btnPrimary =
  'inline-flex items-center justify-center gap-2 rounded-md bg-zinc-100 px-4 py-2 text-[15px] font-medium text-zinc-900 transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-40'

export const btnSecondary =
  'inline-flex items-center justify-center gap-2 rounded-md border border-zinc-800 px-3 py-1.5 text-[15px] font-medium text-zinc-300 transition-colors hover:border-zinc-700 hover:text-zinc-100 disabled:cursor-not-allowed disabled:opacity-40'

export const btnSmall =
  'inline-flex items-center justify-center gap-1.5 rounded border border-zinc-800 px-2.5 py-1 text-[13px] font-medium text-zinc-300 transition-colors hover:border-zinc-700 hover:text-zinc-100 disabled:cursor-not-allowed disabled:opacity-40'

export const chip =
  'inline-flex items-center rounded border border-zinc-800/80 px-2 py-0.5 text-[13px] text-zinc-500'

/** Understated section label used above lists and panels. */
export const eyebrow = 'text-xs font-medium uppercase tracking-[0.14em] text-zinc-500'

export const tabButton =
  'relative px-1 pb-2.5 pt-1 text-[15px] transition-colors focus-visible:outline-none'

export const tabButtonActive = 'text-zinc-100'
export const tabButtonInactive = 'text-zinc-500 hover:text-zinc-300'
