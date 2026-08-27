/**
 * SSE client for `/api/ask/stream`.
 *
 * Written by hand rather than with `EventSource` for one reason that matters: the
 * browser's `EventSource` can only issue GET requests, and the ask endpoint needs a
 * POST body (question, mode, filters, document scope). `fetch` + a `ReadableStream`
 * reader is the standard workaround, and it also gives us `AbortController`, so
 * navigating away actually stops the server generating tokens for nobody.
 *
 * The parser buffers across chunk boundaries. A naive implementation splits each
 * network chunk on "\n\n" and loses any event that straddles two chunks — which, with
 * Arabic text at ~3 bytes per character, happens constantly.
 */

import type { CitationView, PassageView, RetrievalMode } from './api'

export interface AskRequest {
  question: string
  mode?: RetrievalMode
  topK?: number
  language?: string
  docIds?: string[]
}

export interface StreamHandlers {
  onStart?: (traceId: string) => void
  onSources?: (passages: PassageView[]) => void
  onToken?: (text: string) => void
  onCitations?: (answer: string, citations: CitationView[]) => void
  onDone?: (payload: DonePayload) => void
  onError?: (detail: string) => void
}

export interface DonePayload {
  answer: string
  refused: boolean
  trace_id: string | null
  citations: CitationView[]
  completion_tokens: number
  generation_ms: number
  tokens_per_second: number
}

interface SseEvent {
  event: string
  data: string
}

/** Parse a buffer into complete SSE frames, returning the unconsumed remainder. */
export function parseFrames(buffer: string): { events: SseEvent[]; rest: string } {
  const events: SseEvent[] = []
  const blocks = buffer.split('\n\n')
  // The final block may be incomplete — keep it for the next chunk.
  const rest = blocks.pop() ?? ''

  for (const block of blocks) {
    if (!block.trim() || block.startsWith(':')) continue
    let event = 'message'
    const dataLines: string[] = []
    for (const line of block.split('\n')) {
      if (line.startsWith('event: ')) event = line.slice(7)
      else if (line.startsWith('data: ')) dataLines.push(line.slice(6))
    }
    if (dataLines.length > 0) events.push({ event, data: dataLines.join('\n') })
  }
  return { events, rest }
}

export async function streamAnswer(
  request: AskRequest,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch('/api/ask/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal,
    body: JSON.stringify({
      question: request.question,
      mode: request.mode ?? 'hybrid+rerank',
      top_k: request.topK ?? 8,
      language: request.language ?? '',
      doc_ids: request.docIds ?? [],
    }),
  })

  if (!response.ok || !response.body) {
    let detail = response.statusText
    try {
      const body = (await response.json()) as { detail?: string }
      if (body.detail) detail = body.detail
    } catch {
      // keep statusText
    }
    handlers.onError?.(detail)
    return
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const { events, rest } = parseFrames(buffer)
      buffer = rest

      for (const frame of events) {
        let payload: unknown
        try {
          payload = JSON.parse(frame.data)
        } catch {
          continue
        }
        switch (frame.event) {
          case 'start':
            handlers.onStart?.((payload as { trace_id: string }).trace_id)
            break
          case 'sources':
            handlers.onSources?.((payload as { passages: PassageView[] }).passages)
            break
          case 'token':
            handlers.onToken?.((payload as { text: string }).text)
            break
          case 'citations': {
            const data = payload as { answer: string; citations: CitationView[] }
            handlers.onCitations?.(data.answer, data.citations)
            break
          }
          case 'done':
            handlers.onDone?.(payload as DonePayload)
            break
          case 'error':
            handlers.onError?.((payload as { detail: string }).detail)
            break
        }
      }
    }
  } finally {
    reader.releaseLock()
  }
}
