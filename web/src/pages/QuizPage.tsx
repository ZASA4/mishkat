import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Sparkles, Check, X } from 'lucide-react'
import { api, type Quiz, type QuizResult } from '@/lib/api'
import { useAppState } from '@/hooks/app-state-context'
import { Badge, Button, Card, EmptyState, Input, Spinner, Textarea } from '@/components/ui/primitives'
import { cn, dirOf } from '@/lib/utils'

export function QuizPage() {
  const { t } = useAppState()
  const [topic, setTopic] = useState('')
  const [quiz, setQuiz] = useState<Quiz | null>(null)
  const [answers, setAnswers] = useState<Record<string, string>>({})
  const [result, setResult] = useState<QuizResult | null>(null)

  const generate = useMutation({
    mutationFn: (value: string) => api.quiz(value, 4, 2),
    onSuccess: (data) => {
      setQuiz(data.quiz)
      setAnswers({})
      setResult(null)
    },
  })

  const grade = useMutation({
    mutationFn: () => api.gradeQuiz(quiz as Quiz, answers),
    onSuccess: setResult,
  })

  const feedbackFor = (questionId: string) =>
    result?.responses.find((response) => response.question_id === questionId)

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-4 overflow-y-auto scrollbar-thin p-4">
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

      {generate.isError ? <EmptyState title={t('error')} detail={String(generate.error)} /> : null}
      {generate.isPending ? <EmptyState title={t('loading')} detail={t('thinking')} /> : null}

      {result ? (
        <Card className="border-primary p-4">
          <p className="text-lg font-semibold">
            {t('score')}: {result.correct_count} / {result.total_count} (
            {(result.score * 100).toFixed(0)}%)
          </p>
        </Card>
      ) : null}

      {quiz?.questions.map((question, position) => {
        const feedback = feedbackFor(question.question_id)
        return (
          <Card key={question.question_id} className="p-4">
            <div className="mb-2 flex items-start gap-2">
              <span className="tabular-nums text-sm text-muted-foreground">{position + 1}.</span>
              <p dir={dirOf(question.prompt)} className="flex-1 font-medium">
                {question.prompt}
              </p>
              <Badge tone="neutral">{question.kind}</Badge>
            </div>

            {question.kind === 'mcq' ? (
              <ul className="space-y-1.5">
                {question.choices.map((choice) => {
                  const selected = answers[question.question_id] === choice.key
                  const isCorrect = feedback && question.correct_key === choice.key
                  const isWrongPick = feedback && selected && !feedback.correct
                  return (
                    <li key={choice.key}>
                      <label
                        className={cn(
                          'flex cursor-pointer items-start gap-2 rounded-md border p-2 text-sm',
                          selected && !feedback && 'border-primary bg-accent',
                          isCorrect && 'border-emerald-500 bg-emerald-50 dark:bg-emerald-950/40',
                          isWrongPick && 'border-destructive bg-destructive/10',
                        )}
                      >
                        <input
                          type="radio"
                          name={question.question_id}
                          value={choice.key}
                          checked={selected}
                          disabled={Boolean(result)}
                          onChange={() =>
                            setAnswers((current) => ({
                              ...current,
                              [question.question_id]: choice.key,
                            }))
                          }
                          className="mt-1"
                        />
                        <span className="font-medium">{choice.key}.</span>
                        <span dir={dirOf(choice.text)} className="flex-1">
                          {choice.text}
                        </span>
                        {isCorrect ? <Check className="h-4 w-4 text-emerald-600" /> : null}
                        {isWrongPick ? <X className="h-4 w-4 text-destructive" /> : null}
                      </label>
                    </li>
                  )
                })}
              </ul>
            ) : (
              <Textarea
                rows={2}
                value={answers[question.question_id] ?? ''}
                disabled={Boolean(result)}
                dir={dirOf(answers[question.question_id] ?? '')}
                onChange={(event) =>
                  setAnswers((current) => ({
                    ...current,
                    [question.question_id]: event.target.value,
                  }))
                }
                placeholder={t('yourAnswer')}
                aria-label={t('yourAnswer')}
              />
            )}

            {feedback ? (
              <div
                className={cn(
                  'mt-3 rounded-md border-s-4 p-2 text-sm',
                  feedback.correct
                    ? 'border-emerald-500 bg-emerald-50 dark:bg-emerald-950/40'
                    : 'border-amber-500 bg-amber-50 dark:bg-amber-950/40',
                )}
              >
                <p dir={dirOf(feedback.feedback)}>{feedback.feedback}</p>
                {feedback.missing_keywords.length > 0 ? (
                  <p className="mt-1 text-xs text-muted-foreground">
                    {feedback.missing_keywords.join(' · ')}
                  </p>
                ) : null}
              </div>
            ) : null}

            <p className="mt-2 text-xs text-muted-foreground" dir={dirOf(question.source_title)}>
              {question.source_title} — {question.locator_label}
            </p>
          </Card>
        )
      })}

      {quiz && !result ? (
        <Button onClick={() => grade.mutate()} disabled={grade.isPending}>
          {grade.isPending ? <Spinner className="h-4 w-4" /> : null}
          {t('submit')}
        </Button>
      ) : null}

      {!quiz && !generate.isPending ? (
        <EmptyState title={t('empty')} detail={t('topicPlaceholder')} />
      ) : null}
    </div>
  )
}
