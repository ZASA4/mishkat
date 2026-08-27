import { Fragment, useMemo } from 'react'
import type { CitationView } from '@/lib/api'
import { CitationChip } from './CitationChip'
import { dirOf } from '@/lib/utils'

/** `[3]`, `[3][5]` and Arabic-Indic digits — the shapes the backend also parses. */
const MARKER = /\[\s*([0-9٠-٩]+)\s*\]/g

function foldDigits(value: string): number {
  const ascii = [...value]
    .map((char) => (char >= '٠' && char <= '٩' ? String(char.charCodeAt(0) - 0x0660) : char))
    .join('')
  return Number.parseInt(ascii, 10)
}

/**
 * Render an answer with its `[n]` markers replaced by citation chips.
 *
 * Splitting on the marker regex rather than using `dangerouslySetInnerHTML` keeps model
 * output out of the HTML parser entirely: the answer is untrusted text, and a model that
 * emits `<script>` should produce visible characters, not a script tag.
 */
export function AnswerText({
  text,
  citations,
  onOpenCitation,
  activeChunkId,
}: {
  text: string
  citations: CitationView[]
  onOpenCitation: (citation: CitationView) => void
  activeChunkId?: string | null
}) {
  const byMarker = useMemo(
    () => new Map(citations.map((citation) => [citation.marker, citation])),
    [citations],
  )

  const parts = useMemo(() => {
    const output: Array<{ kind: 'text'; value: string } | { kind: 'cite'; marker: number }> = []
    let lastIndex = 0
    for (const match of text.matchAll(MARKER)) {
      const index = match.index ?? 0
      if (index > lastIndex) output.push({ kind: 'text', value: text.slice(lastIndex, index) })
      output.push({ kind: 'cite', marker: foldDigits(match[1] ?? '') })
      lastIndex = index + match[0].length
    }
    if (lastIndex < text.length) output.push({ kind: 'text', value: text.slice(lastIndex) })
    return output
  }, [text])

  return (
    <div dir={dirOf(text)} className="whitespace-pre-wrap leading-relaxed">
      {parts.map((part, index) => {
        if (part.kind === 'text') return <Fragment key={index}>{part.value}</Fragment>
        const citation = byMarker.get(part.marker)
        if (!citation) return <Fragment key={index}>[{part.marker}]</Fragment>
        return (
          <CitationChip
            key={index}
            citation={citation}
            onOpen={onOpenCitation}
            active={activeChunkId === citation.chunk_id}
          />
        )
      })}
    </div>
  )
}
