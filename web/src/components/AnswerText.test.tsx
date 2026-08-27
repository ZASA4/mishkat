import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { AnswerText } from './AnswerText'
import { AppStateProvider } from '@/hooks/useAppState'
import type { CitationView } from '@/lib/api'

function citation(marker: number, title = 'Transformers'): CitationView {
  return {
    marker,
    chunk_id: `chunk-${marker}`,
    doc_id: 'doc',
    title,
    source_path: 'sample_docs/x.md',
    source_name: 'x.md',
    source_kind: 'markdown',
    locator: {
      kind: 'page',
      label: `p. ${marker}`,
      label_ar: `ص ${marker}`,
      page: marker,
      slide: null,
      start_seconds: null,
      end_seconds: null,
      anchor: null,
    },
    quote: 'the cited sentence',
    char_start: 0,
    char_end: 18,
    score: 0.9,
    derived: false,
  }
}

function renderAnswer(text: string, citations: CitationView[], onOpen = vi.fn()) {
  render(
    <AppStateProvider>
      <AnswerText text={text} citations={citations} onOpenCitation={onOpen} />
    </AppStateProvider>,
  )
  return onOpen
}

describe('AnswerText', () => {
  it('replaces a marker with a citation chip', () => {
    renderAnswer('Attention scales by root d_k. [1]', [citation(1)])
    expect(screen.getByRole('button')).toHaveTextContent('Transformers')
    expect(screen.getByRole('button')).toHaveTextContent('p. 1')
  })

  it('renders consecutive markers as separate chips', () => {
    renderAnswer('A claim. [1][2]', [citation(1), citation(2, 'Linear Models')])
    expect(screen.getAllByRole('button')).toHaveLength(2)
  })

  it('parses Arabic-Indic marker digits', () => {
    renderAnswer('ادّعاء. [٢]', [citation(2)])
    expect(screen.getByRole('button')).toBeInTheDocument()
  })

  it('leaves an unresolvable marker as literal text rather than dropping it', () => {
    // Silently swallowing [7] would hide the fact that the model cited a passage it was
    // never given, which is exactly the failure the eval measures.
    renderAnswer('A claim. [7]', [citation(1)])
    expect(screen.queryByRole('button')).toBeNull()
    expect(screen.getByText(/\[7\]/)).toBeInTheDocument()
  })

  it('never interprets model output as HTML', () => {
    renderAnswer('<script>alert(1)</script> is not markup. [1]', [citation(1)])
    expect(screen.getByText(/<script>/)).toBeInTheDocument()
    expect(document.querySelector('script')).toBeNull()
  })

  it('sets the direction from the answer language', () => {
    const { container } = render(
      <AppStateProvider>
        <AnswerText
          text="الانتباه الذاتي يربط الرموز. [1]"
          citations={[citation(1)]}
          onOpenCitation={vi.fn()}
        />
      </AppStateProvider>,
    )
    expect(container.querySelector('[dir="rtl"]')).not.toBeNull()
  })

  it('calls back with the citation when a chip is clicked', async () => {
    const onOpen = renderAnswer('A claim. [1]', [citation(1)])
    await userEvent.click(screen.getByRole('button'))
    expect(onOpen).toHaveBeenCalledWith(expect.objectContaining({ marker: 1 }))
  })

  it('renders plain text with no markers unchanged', () => {
    renderAnswer('No citations here at all.', [])
    expect(screen.getByText('No citations here at all.')).toBeInTheDocument()
  })
})
