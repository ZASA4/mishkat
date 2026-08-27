import { useEffect, useMemo, useState } from 'react'
import { Document, Page, pdfjs } from 'react-pdf'
import { X, ExternalLink, ChevronLeft, ChevronRight } from 'lucide-react'
import type { CitationView } from '@/lib/api'
import { api } from '@/lib/api'
import { useAppState } from '@/hooks/app-state-context'
import { Badge, Button, Spinner } from './ui/primitives'
import { cn, dirOf, formatTimestamp } from '@/lib/utils'

// react-pdf needs a worker. Resolving it from the installed package rather than a CDN
// keeps the app working with no network, which is the entire premise of the product.
pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  'pdfjs-dist/build/pdf.worker.min.mjs',
  import.meta.url,
).toString()

interface SourceViewerProps {
  citation: CitationView | null
  onClose: () => void
}

/**
 * Opens the file behind a citation at the exact page, slide, section or timestamp.
 *
 * PDFs render the real page with the cited passage quoted beneath it. Only PDFs get
 * page rendering — PPTX and DOCX have no client-side renderer that works offline, so
 * those show the quoted span and a link to open the file in the OS handler. That is a
 * smaller promise than "preview everything", and it is one the app can actually keep.
 */
export function SourceViewer({ citation, onClose }: SourceViewerProps) {
  const { t, locale } = useAppState()
  const [pageCount, setPageCount] = useState(0)
  const [page, setPage] = useState(1)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    setPage(citation?.locator.page ?? 1)
    setFailed(false)
  }, [citation])

  const fileUrl = useMemo(
    () => (citation ? api.sourceUrl(citation.source_path) : null),
    [citation],
  )

  if (!citation || !fileUrl) return null

  const isPdf = citation.source_kind === 'pdf'
  const label = locale === 'ar' ? citation.locator.label_ar : citation.locator.label
  const timestamp =
    citation.locator.kind === 'timestamp' && citation.locator.start_seconds !== null
      ? formatTimestamp(citation.locator.start_seconds)
      : null

  return (
    <aside
      className="flex h-full w-full flex-col border-s bg-card"
      aria-label={t('openSource')}
    >
      <header className="flex items-start justify-between gap-2 border-b p-3">
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold" dir={dirOf(citation.title)}>
            {citation.title}
          </p>
          <div className="mt-1 flex flex-wrap items-center gap-1.5">
            <Badge tone="accent">{label}</Badge>
            <span className="truncate text-xs text-muted-foreground">
              {citation.source_name}
            </span>
            {citation.derived ? <Badge tone="warn">{t('derived')}</Badge> : null}
          </div>
        </div>
        <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close">
          <X className="h-4 w-4" />
        </Button>
      </header>

      <div className="flex-1 overflow-auto scrollbar-thin p-3">
        <blockquote
          dir={dirOf(citation.quote)}
          className="mb-3 rounded-md border-s-4 border-primary bg-accent/50 p-3 text-sm leading-relaxed"
        >
          {citation.quote}
        </blockquote>

        {timestamp ? (
          <audio controls preload="none" src={fileUrl} className="w-full">
            <track kind="captions" />
          </audio>
        ) : null}

        {isPdf && !failed ? (
          <div className="flex flex-col items-center gap-2">
            <Document
              file={fileUrl}
              onLoadSuccess={({ numPages }) => setPageCount(numPages)}
              onLoadError={() => setFailed(true)}
              loading={<Spinner className="my-8" />}
              error={null}
            >
              <Page
                pageNumber={Math.min(Math.max(page, 1), pageCount || 1)}
                width={380}
                renderAnnotationLayer={false}
                renderTextLayer={false}
                className="overflow-hidden rounded border shadow-sm"
              />
            </Document>
            {pageCount > 1 ? (
              <div className="flex items-center gap-2 text-xs">
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => setPage((value) => Math.max(1, value - 1))}
                  disabled={page <= 1}
                  aria-label={t('previous')}
                >
                  <ChevronLeft className="h-4 w-4" />
                </Button>
                <span className="tabular-nums text-muted-foreground">
                  {page} / {pageCount}
                </span>
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => setPage((value) => Math.min(pageCount, value + 1))}
                  disabled={page >= pageCount}
                  aria-label={t('next')}
                >
                  <ChevronRight className="h-4 w-4" />
                </Button>
              </div>
            ) : null}
          </div>
        ) : null}
      </div>

      <footer className="border-t p-3">
        <a
          href={fileUrl}
          target="_blank"
          rel="noreferrer"
          className={cn(
            'inline-flex w-full items-center justify-center gap-2 rounded-md border',
            'px-3 py-2 text-sm hover:bg-accent',
          )}
        >
          <ExternalLink className="h-4 w-4" />
          {t('openSource')}
        </a>
      </footer>
    </aside>
  )
}
