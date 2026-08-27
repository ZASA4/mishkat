import type { CitationView } from '@/lib/api'
import { useAppState } from '@/hooks/app-state-context'
import { sourceIcon } from '@/lib/source-icons'
import { cn, dirOf } from '@/lib/utils'

/**
 * The inline `[n]` marker rendered as a clickable chip.
 *
 * The locator label is taken from the citation in the *interface* language, not the
 * document's — a reader working in Arabic wants "ص 4" even when the source is English.
 * The backend sends both, precisely so the frontend never has to build one.
 */
export function CitationChip({
  citation,
  onOpen,
  active = false,
}: {
  citation: CitationView
  onOpen: (citation: CitationView) => void
  active?: boolean
}) {
  const { locale, t } = useAppState()
  const Icon = sourceIcon(citation.source_kind)
  const label = locale === 'ar' ? citation.locator.label_ar : citation.locator.label

  return (
    <button
      type="button"
      onClick={() => onOpen(citation)}
      title={`${citation.title} — ${label}${citation.derived ? ` (${t('derived')})` : ''}`}
      className={cn(
        'mx-0.5 inline-flex max-w-[18rem] translate-y-[1px] items-center gap-1 rounded-full border',
        'px-1.5 py-0.5 align-baseline text-[0.72rem] font-medium transition-colors',
        active
          ? 'border-primary bg-primary text-primary-foreground'
          : 'border-border bg-accent text-accent-foreground hover:border-primary/60 hover:bg-primary/10',
        citation.derived && !active && 'border-dashed',
      )}
    >
      <span className="tabular-nums font-semibold">{citation.marker}</span>
      <Icon className="h-3 w-3 shrink-0 opacity-70" aria-hidden />
      <span className="truncate" dir={dirOf(citation.title)}>
        {citation.title}
      </span>
      <span className="shrink-0 opacity-70">{label}</span>
    </button>
  )
}
