import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  MessageSquare,
  Library,
  Layers,
  ClipboardList,
  BarChart3,
  Languages,
  Moon,
  Sun,
  CircleDot,
} from 'lucide-react'
import { api } from '@/lib/api'
import { useAppState } from '@/hooks/app-state-context'
import { useKeyboard, type Shortcut } from '@/hooks/useKeyboard'
import { ChatPage } from '@/pages/ChatPage'
import { LibraryPage } from '@/pages/LibraryPage'
import { FlashcardsPage } from '@/pages/FlashcardsPage'
import { QuizPage } from '@/pages/QuizPage'
import { MetricsPage } from '@/pages/MetricsPage'
import { Badge, Button } from '@/components/ui/primitives'
import { cn } from '@/lib/utils'

const TABS = [
  { id: 'chat', icon: MessageSquare, key: 'chat', shortcut: 'c' },
  { id: 'library', icon: Library, key: 'library', shortcut: 'l' },
  { id: 'flashcards', icon: Layers, key: 'flashcards', shortcut: 'f' },
  { id: 'quiz', icon: ClipboardList, key: 'quiz', shortcut: 'q' },
  { id: 'metrics', icon: BarChart3, key: 'metrics', shortcut: 'm' },
] as const

type TabId = (typeof TABS)[number]['id']

export function App() {
  const { t, locale, toggleLocale, theme, toggleTheme } = useAppState()
  const [tab, setTab] = useState<TabId>('chat')

  // Polled rather than fetched once: the API can come up after the page, and a health
  // banner that never clears is worse than no banner.
  const health = useQuery({
    queryKey: ['health'],
    queryFn: api.health,
    refetchInterval: 30_000,
    retry: 1,
  })

  const shortcuts = useMemo<Shortcut[]>(
    () => [
      ...TABS.map((entry) => ({
        key: entry.shortcut,
        handler: () => setTab(entry.id),
        description: `${entry.shortcut} → ${entry.key}`,
      })),
      { key: 'd', handler: toggleTheme, description: 'd theme' },
      { key: 'a', handler: toggleLocale, description: 'a language' },
    ],
    [toggleTheme, toggleLocale],
  )
  useKeyboard(shortcuts)

  const degraded = health.data && health.data.status !== 'ok'

  return (
    <div className="flex h-dvh flex-col bg-background">
      <header className="flex shrink-0 items-center gap-3 border-b px-4 py-2">
        <div className="flex items-baseline gap-2">
          <span aria-hidden className="text-lg">🕯️</span>
          <h1 className="text-base font-semibold tracking-tight">{t('appName')}</h1>
        </div>

        <nav className="ms-2 flex gap-0.5" aria-label="Sections">
          {TABS.map((entry) => {
            const Icon = entry.icon
            const active = tab === entry.id
            return (
              <button
                key={entry.id}
                type="button"
                onClick={() => setTab(entry.id)}
                aria-current={active ? 'page' : undefined}
                title={`${t(entry.key)} (${entry.shortcut})`}
                className={cn(
                  'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-sm transition-colors',
                  active
                    ? 'bg-secondary font-medium text-secondary-foreground'
                    : 'text-muted-foreground hover:bg-accent hover:text-accent-foreground',
                )}
              >
                <Icon className="h-4 w-4" aria-hidden />
                <span className="hidden md:inline">{t(entry.key)}</span>
              </button>
            )
          })}
        </nav>

        <div className="ms-auto flex items-center gap-1">
          {health.data ? (
            <Badge tone={degraded ? 'warn' : 'good'} title={health.data.index_detail}>
              <CircleDot className="h-3 w-3" aria-hidden />
              <span className="hidden sm:inline">
                {degraded ? health.data.status : health.data.device}
              </span>
            </Badge>
          ) : null}
          <Button variant="ghost" size="icon" onClick={toggleLocale} title={`${t('language')} (a)`}>
            <Languages className="h-4 w-4" />
            <span className="sr-only">{locale === 'en' ? 'العربية' : 'English'}</span>
          </Button>
          <Button variant="ghost" size="icon" onClick={toggleTheme} title={`${t('theme')} (d)`}>
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            <span className="sr-only">{t('theme')}</span>
          </Button>
        </div>
      </header>

      {degraded && health.data ? (
        <p className="shrink-0 bg-amber-100 px-4 py-1.5 text-xs text-amber-900 dark:bg-amber-950 dark:text-amber-200">
          {health.data.index_ready ? t('llmNotReady') : t('indexNotReady')}{' '}
          <span className="opacity-70">
            {health.data.index_ready ? health.data.llm_detail : health.data.index_detail}
          </span>
        </p>
      ) : null}

      <main className="min-h-0 flex-1">
        {tab === 'chat' ? <ChatPage /> : null}
        {tab === 'library' ? <LibraryPage /> : null}
        {tab === 'flashcards' ? <FlashcardsPage /> : null}
        {tab === 'quiz' ? <QuizPage /> : null}
        {tab === 'metrics' ? <MetricsPage /> : null}
      </main>
    </div>
  )
}
