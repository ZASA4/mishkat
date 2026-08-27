import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { type Locale, t as translate } from '@/lib/i18n'
import { AppStateContext, type AppState, type Theme } from './app-state-context'

const LOCALE_KEY = 'mishkat.locale'
const THEME_KEY = 'mishkat.theme'

function readStored<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  // Wrapped because a private window, cleared site data, or a browser configured to
  // block storage all throw here rather than returning null.
  try {
    const value = window.localStorage.getItem(key)
    return allowed.includes(value as T) ? (value as T) : fallback
  } catch {
    return fallback
  }
}

function store(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value)
  } catch {
    // A preference that cannot be persisted is not worth breaking the app over.
  }
}

export function AppStateProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(() => readStored(LOCALE_KEY, ['en', 'ar'], 'en'))
  const [theme, setTheme] = useState<Theme>(() => {
    const stored = readStored(THEME_KEY, ['light', 'dark', 'system'] as const, 'system')
    if (stored === 'light' || stored === 'dark') return stored
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  })

  useEffect(() => {
    const root = document.documentElement
    root.classList.toggle('dark', theme === 'dark')
    root.lang = locale
    root.dir = locale === 'ar' ? 'rtl' : 'ltr'
  }, [theme, locale])

  const setLocale = useCallback((next: Locale) => {
    setLocaleState(next)
    store(LOCALE_KEY, next)
  }, [])

  const toggleLocale = useCallback(() => {
    setLocaleState((current) => {
      const next: Locale = current === 'en' ? 'ar' : 'en'
      store(LOCALE_KEY, next)
      return next
    })
  }, [])

  const toggleTheme = useCallback(() => {
    setTheme((current) => {
      const next: Theme = current === 'light' ? 'dark' : 'light'
      store(THEME_KEY, next)
      return next
    })
  }, [])

  const value = useMemo<AppState>(
    () => ({
      locale,
      setLocale,
      toggleLocale,
      theme,
      toggleTheme,
      t: (key, vars) => translate(locale, key, vars),
      dir: locale === 'ar' ? 'rtl' : 'ltr',
    }),
    [locale, setLocale, toggleLocale, theme, toggleTheme],
  )

  return <AppStateContext.Provider value={value}>{children}</AppStateContext.Provider>
}
