import { createContext, useContext } from 'react'
import type { Locale, StringKey } from '@/lib/i18n'

export type Theme = 'light' | 'dark'

export interface AppState {
  locale: Locale
  setLocale: (locale: Locale) => void
  toggleLocale: () => void
  theme: Theme
  toggleTheme: () => void
  t: (key: StringKey, vars?: Record<string, string | number>) => string
  /** Layout direction implied by the interface language. */
  dir: 'ltr' | 'rtl'
}

// Split from the provider component so the provider file exports only a component,
// which is what React Fast Refresh needs to preserve state across edits.
export const AppStateContext = createContext<AppState | null>(null)

export function useAppState(): AppState {
  const value = useContext(AppStateContext)
  if (value === null) throw new Error('useAppState must be used inside AppStateProvider')
  return value
}
