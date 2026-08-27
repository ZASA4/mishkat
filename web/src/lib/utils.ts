import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

/** Merge Tailwind classes, with later classes winning conflicts. */
export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs))
}

/**
 * Whether a string should be laid out right-to-left.
 *
 * Mirrors `mishkat.arabic.is_rtl` on the backend: the ratio is computed over *letters*
 * only, so a mostly-Arabic sentence containing "self-attention" and a number still
 * reads as Arabic. Keeping the two implementations in agreement matters — a citation
 * chip whose direction disagrees with the answer beside it looks broken.
 */
export function isRtl(text: string): boolean {
  const letters = [...text].filter((char) => /\p{L}/u.test(char))
  if (letters.length === 0) return false
  const arabic = letters.filter((char) => /[؀-ۿݐ-ݿࢠ-ࣿ]/u.test(char))
  return arabic.length / letters.length >= 0.5
}

/** Direction attribute for a piece of user-visible text. */
export function dirOf(text: string): 'rtl' | 'ltr' {
  return isRtl(text) ? 'rtl' : 'ltr'
}

/** Format seconds as mm:ss, matching the backend's timestamp locator labels. */
export function formatTimestamp(seconds: number): string {
  const total = Math.round(seconds)
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60
  const pad = (value: number) => value.toString().padStart(2, '0')
  return hours > 0 ? `${hours}:${pad(minutes)}:${pad(secs)}` : `${pad(minutes)}:${pad(secs)}`
}

/** Human-readable duration for latency figures. */
export function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`
  return `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`
}
