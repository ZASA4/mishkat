import { useCallback, useMemo, useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Sparkles, RotateCcw } from 'lucide-react'
import { api, type Flashcard } from '@/lib/api'
import { useAppState } from '@/hooks/app-state-context'
import { useKeyboard, type Shortcut } from '@/hooks/useKeyboard'
import { Badge, Button, Card, EmptyState, Input, Spinner } from '@/components/ui/primitives'
import { dirOf } from '@/lib/utils'

/**
 * Review grades map to FSRS ratings 1–4. The intervals shown on the buttons come from
 * the server so the numbers a learner sees are the ones the scheduler will actually use.
 */
const GRADES = [
  { rating: 1, key: 'again', tone: 'destructive' },
  { rating: 2, key: 'hard', tone: 'secondary' },
  { rating: 3, key: 'good', tone: 'primary' },
  { rating: 4, key: 'easy', tone: 'outline' },
] as const

export function FlashcardsPage() {
  const { t } = useAppState()
  const [topic, setTopic] = useState('')
  const [cards, setCards] = useState<Flashcard[]>([])
  const [index, setIndex] = useState(0)
  const [revealed, setRevealed] = useState(false)
  const [reviewed, setReviewed] = useState<Record<string, number>>({})

  const generate = useMutation({
    mutationFn: (value: string) => api.flashcards(value, 10),
    onSuccess: (data) => {
      setCards(data.cards)
      setIndex(0)
      setRevealed(false)
      setReviewed({})
    },
  })

  const card = cards[index]

  const grade = useCallback(
    (rating: number) => {
      if (!card) return
      setReviewed((current) => ({ ...current, [card.card_id]: rating }))
      setRevealed(false)
      setIndex((current) => Math.min(current + 1, cards.length))
    },
    [card, cards.length],
  )

  const shortcuts = useMemo<Shortcut[]>(
    () => [
      { key: ' ', handler: () => setRevealed((value) => !value), description: 'Space reveal' },
      ...GRADES.map((entry) => ({
        key: String(entry.rating),
        handler: () => revealed && grade(entry.rating),
        description: `${entry.rating} ${entry.key}`,
      })),
    ],
    [revealed, grade],
  )
  useKeyboard(shortcuts, cards.length > 0)

  return (
    <div className="mx-auto flex w-full max-w-2xl flex-col gap-4 overflow-y-auto scrollbar-thin p-4">
      <form
        onSubmit={(event) => {
          event.preventDefault()
          if (topic.trim()) generate.mutate(topic.trim())
        }}
        className="flex gap-2"
      >
        <Input
          value={topic}
          onChange={(event) => setTopic(event.target.value)}
          dir={dirOf(topic)}
          placeholder={t('topicPlaceholder')}
          aria-label={t('topic')}
        />
        <Button type="submit" disabled={generate.isPending || topic.trim().length === 0}>
          {generate.isPending ? <Spinner className="h-4 w-4" /> : <Sparkles className="h-4 w-4" />}
          {t('generate')}
        </Button>
      </form>

      {generate.isError ? (
        <EmptyState title={t('error')} detail={String(generate.error)} />
      ) : null}

      {generate.isPending ? (
        <EmptyState title={t('loading')} detail={t('thinking')} />
      ) : null}

      {cards.length > 0 && index >= cards.length ? (
        <EmptyState
          title={`${t('score')}: ${Object.keys(reviewed).length} / ${cards.length}`}
          action={
            <Button
              variant="outline"
              onClick={() => {
                setIndex(0)
                setRevealed(false)
                setReviewed({})
              }}
            >
              <RotateCcw className="h-4 w-4" />
              {t('retry')}
            </Button>
          }
        />
      ) : null}

      {card ? (
        <>
          <p className="text-center text-xs text-muted-foreground">
            {t('cardOf', { n: index + 1, total: cards.length })}
          </p>
          <Card className="min-h-[14rem] p-6">
            <p dir={dirOf(card.front)} className="text-lg font-medium">
              {card.front}
            </p>
            {revealed ? (
              <div className="mt-4 animate-fade-in border-t pt-4">
                <p dir={dirOf(card.back)} className="leading-relaxed">
                  {card.back}
                </p>
                <p className="mt-3 text-xs text-muted-foreground" dir={dirOf(card.source_title)}>
                  {card.source_title} — {card.locator_label}
                </p>
              </div>
            ) : null}
          </Card>

          {revealed ? (
            <div className="grid grid-cols-4 gap-2">
              {GRADES.map((entry) => (
                <Button
                  key={entry.rating}
                  variant={entry.tone}
                  onClick={() => grade(entry.rating)}
                  className="flex-col gap-0 py-2 text-xs"
                >
                  <span>{t(entry.key)}</span>
                  <span className="opacity-60">{entry.rating}</span>
                </Button>
              ))}
            </div>
          ) : (
            <Button onClick={() => setRevealed(true)}>{t('show')}</Button>
          )}

          <div className="flex flex-wrap justify-center gap-1">
            {card.tags.map((tag) => (
              <Badge key={tag} tone="neutral">
                {tag}
              </Badge>
            ))}
          </div>
        </>
      ) : cards.length === 0 && !generate.isPending ? (
        <EmptyState title={t('empty')} detail={t('topicPlaceholder')} />
      ) : null}
    </div>
  )
}
