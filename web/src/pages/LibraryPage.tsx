import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Search } from 'lucide-react'
import { api, type PassageView } from '@/lib/api'
import { useAppState } from '@/hooks/app-state-context'
import { sourceIcon } from '@/lib/source-icons'
import { Badge, Button, Card, EmptyState, Input, Skeleton, Spinner } from '@/components/ui/primitives'
import { dirOf, formatMs } from '@/lib/utils'

export function LibraryPage() {
  const { t } = useAppState()
  const [query, setQuery] = useState('')
  const [submitted, setSubmitted] = useState('')

  const library = useQuery({ queryKey: ['library'], queryFn: api.library })
  const search = useQuery({
    queryKey: ['search', submitted],
    queryFn: () => api.search(submitted, 'hybrid', '', 8),
    enabled: submitted.length > 0,
  })

  return (
    <div className="space-y-4 overflow-y-auto scrollbar-thin p-4">
      <form
        onSubmit={(event) => {
          event.preventDefault()
          setSubmitted(query.trim())
        }}
        className="flex gap-2"
      >
        <Input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          dir={dirOf(query)}
          placeholder={t('askPlaceholder')}
          aria-label={t('askPlaceholder')}
        />
        <Button type="submit" disabled={query.trim().length === 0}>
          <Search className="h-4 w-4" />
        </Button>
      </form>

      {search.isFetching ? <Spinner /> : null}
      {search.data ? (
        <section className="space-y-2">
          <p className="text-xs text-muted-foreground">
            {search.data.passages.length} · {formatMs(search.data.elapsed_ms)}
          </p>
          {search.data.passages.map((passage: PassageView) => (
            <Card key={passage.chunk_id} className="p-3">
              <div className="mb-1 flex items-center gap-2 text-xs text-muted-foreground">
                <span className="tabular-nums font-medium">{passage.rank}</span>
                <span className="truncate" dir={dirOf(passage.title)}>
                  {passage.title}
                </span>
                <Badge tone="accent">{passage.locator.label}</Badge>
                <span className="ms-auto tabular-nums">{passage.score.toFixed(3)}</span>
              </div>
              <p dir={dirOf(passage.text)} className="line-clamp-3 text-sm">
                {passage.text}
              </p>
            </Card>
          ))}
        </section>
      ) : null}

      {library.isPending ? (
        <div className="space-y-2">
          {Array.from({ length: 5 }, (_, index) => (
            <Skeleton key={index} className="h-16 w-full" />
          ))}
        </div>
      ) : library.isError ? (
        <EmptyState title={t('indexNotReady')} detail={String(library.error)} />
      ) : (
        <section className="space-y-3">
          <div className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
            <strong className="text-foreground">{library.data.document_count}</strong>
            {t('documents')}
            <span aria-hidden>·</span>
            <strong className="text-foreground">{library.data.chunk_count}</strong>
            {t('chunks')}
            <span aria-hidden>·</span>
            {t('builtWith')} <code className="text-xs">{library.data.embedding_model}</code>
            {Object.entries(library.data.language_counts).map(([code, count]) => (
              <Badge key={code} tone="neutral">
                {code} {count}
              </Badge>
            ))}
          </div>

          <ul className="grid gap-2 sm:grid-cols-2">
            {library.data.documents.map((document) => {
              const Icon = sourceIcon(document.source_kind, document.used_ocr)
              return (
                <li key={document.doc_id}>
                  <Card className="flex items-start gap-3 p-3">
                    <Icon className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-medium" dir={dirOf(document.title)}>
                        {document.title}
                      </p>
                      <p className="truncate text-xs text-muted-foreground">
                        {document.source_name}
                      </p>
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        <Badge tone="neutral">{document.language}</Badge>
                        <Badge tone="neutral">
                          {document.chunks} {t('chunks')}
                        </Badge>
                        {document.used_ocr ? <Badge tone="warn">OCR</Badge> : null}
                      </div>
                    </div>
                  </Card>
                </li>
              )
            })}
          </ul>
        </section>
      )}
    </div>
  )
}
