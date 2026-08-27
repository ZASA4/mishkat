import { Suspense, lazy, useCallback, useMemo, useRef, useState } from 'react'
import { Send, Square, Trash2, Info } from 'lucide-react'
import type { CitationView, RetrievalMode } from '@/lib/api'
import { useAppState } from '@/hooks/app-state-context'
import { useAsk } from '@/hooks/useAsk'
import { useKeyboard, type Shortcut } from '@/hooks/useKeyboard'
import { AnswerText } from '@/components/AnswerText'
import { Badge, Button, Card, EmptyState, Spinner, Textarea } from '@/components/ui/primitives'
import { cn, dirOf, formatMs } from '@/lib/utils'

const MODES: RetrievalMode[] = ['hybrid+rerank', 'hybrid', 'dense', 'bm25']

// react-pdf and its worker are ~1.4 MB and are only needed once a citation is clicked.
// Loading them lazily takes the initial bundle from 633 kB to well under the warning
// threshold, and the viewer is never on the critical path to a first answer.
const SourceViewer = lazy(() =>
  import('@/components/SourceViewer').then((module) => ({ default: module.SourceViewer })),
)

export function ChatPage() {
  const { t, locale } = useAppState()
  const { turns, busy, ask, stop, clear } = useAsk()
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState<RetrievalMode>('hybrid+rerank')
  const [language, setLanguage] = useState('')
  const [openCitation, setOpenCitation] = useState<CitationView | null>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  const submit = useCallback(() => {
    void ask(question, mode, language)
    setQuestion('')
  }, [ask, question, mode, language])

  const shortcuts = useMemo<Shortcut[]>(
    () => [
      { key: 'enter', meta: true, handler: submit, description: '⌘↵ send' },
      { key: 'k', meta: true, handler: () => inputRef.current?.focus(), description: '⌘K focus' },
      { key: 'escape', handler: () => (busy ? stop() : setOpenCitation(null)), description: 'Esc stop / close' },
    ],
    [submit, busy, stop],
  )
  useKeyboard(shortcuts)

  return (
    <div className="flex h-full min-h-0">
      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex-1 space-y-4 overflow-y-auto scrollbar-thin p-4">
          {turns.length === 0 ? (
            <EmptyState
              title={t('tagline')}
              detail={
                locale === 'ar'
                  ? 'كلّ ادّعاء في الإجابة يحمل إسنادًا يفتح المصدر عند الموضع المحدّد.'
                  : 'Every claim in the answer carries a citation that opens the source at the exact spot.'
              }
            />
          ) : null}

          {turns.map((turn) => (
            <div key={turn.id} className="space-y-2 animate-fade-in">
              <div className="flex justify-end">
                <p
                  dir={dirOf(turn.question)}
                  className="max-w-[85%] rounded-lg rounded-se-sm bg-primary px-3 py-2 text-sm text-primary-foreground"
                >
                  {turn.question}
                </p>
              </div>

              <Card className="p-3">
                {turn.error ? (
                  <p className="text-sm text-destructive">
                    {t('error')}: {turn.error}
                  </p>
                ) : turn.answer ? (
                  <>
                    {turn.refused ? (
                      <Badge tone="warn" className="mb-2">
                        <Info className="h-3 w-3" />
                        {t('refused')}
                      </Badge>
                    ) : null}
                    <AnswerText
                      text={turn.answer}
                      citations={turn.citations}
                      onOpenCitation={setOpenCitation}
                      activeChunkId={openCitation?.chunk_id ?? null}
                    />
                  </>
                ) : (
                  <p className="flex items-center gap-2 text-sm text-muted-foreground">
                    <Spinner className="h-3.5 w-3.5" />
                    {t('thinking')}
                  </p>
                )}

                {turn.passages.length > 0 ? (
                  <details className="mt-3 border-t pt-2">
                    <summary className="cursor-pointer text-xs text-muted-foreground">
                      {t('sources')} ({turn.passages.length})
                    </summary>
                    <ul className="mt-2 space-y-1">
                      {turn.passages.map((passage) => (
                        <li
                          key={passage.chunk_id}
                          className="flex items-baseline gap-2 text-xs text-muted-foreground"
                        >
                          <span className="tabular-nums">{passage.rank}.</span>
                          <span className="truncate" dir={dirOf(passage.title)}>
                            {passage.title} — {passage.locator.label}
                          </span>
                          <span className="ms-auto shrink-0 tabular-nums opacity-70">
                            {passage.score.toFixed(3)}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </details>
                ) : null}

                {!turn.streaming && turn.tokensPerSecond > 0 ? (
                  <p className="mt-2 text-[0.7rem] text-muted-foreground">
                    {formatMs(turn.generationMs)} · {turn.tokensPerSecond.toFixed(1)}{' '}
                    {t('tokensPerSecond')}
                    {turn.traceId ? ` · ${t('traceId')} ${turn.traceId.slice(0, 8)}` : ''}
                  </p>
                ) : null}
              </Card>
            </div>
          ))}
        </div>

        <div className="border-t p-3">
          <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
            <label className="flex items-center gap-1.5">
              <span className="text-muted-foreground">{t('retrievalMode')}</span>
              <select
                value={mode}
                onChange={(event) => setMode(event.target.value as RetrievalMode)}
                className="rounded border bg-background px-1.5 py-1"
              >
                {MODES.map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-1.5">
              <span className="text-muted-foreground">{t('language')}</span>
              <select
                value={language}
                onChange={(event) => setLanguage(event.target.value)}
                className="rounded border bg-background px-1.5 py-1"
              >
                <option value="">{t('allLanguages')}</option>
                <option value="ar">{t('arabic')}</option>
                <option value="en">{t('english')}</option>
              </select>
            </label>
            {turns.length > 0 ? (
              <Button variant="ghost" size="sm" onClick={clear} className="ms-auto">
                <Trash2 className="h-3.5 w-3.5" />
              </Button>
            ) : null}
          </div>

          <div className="flex items-end gap-2">
            <Textarea
              ref={inputRef}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  submit()
                }
              }}
              dir={dirOf(question)}
              rows={2}
              placeholder={t('askPlaceholder')}
              aria-label={t('askPlaceholder')}
              className={cn('min-h-[3rem]')}
            />
            <Button
              onClick={busy ? stop : submit}
              disabled={!busy && question.trim().length === 0}
              aria-label={busy ? t('stop') : t('send')}
            >
              {busy ? <Square className="h-4 w-4" /> : <Send className="h-4 w-4" />}
              <span className="hidden sm:inline">{busy ? t('stop') : t('send')}</span>
            </Button>
          </div>
        </div>
      </section>

      {openCitation ? (
        <div className="hidden w-[26rem] shrink-0 lg:block">
          <Suspense
            fallback={
              <div className="flex h-full items-center justify-center border-s bg-card">
                <Spinner />
              </div>
            }
          >
            <SourceViewer citation={openCitation} onClose={() => setOpenCitation(null)} />
          </Suspense>
        </div>
      ) : null}
    </div>
  )
}
