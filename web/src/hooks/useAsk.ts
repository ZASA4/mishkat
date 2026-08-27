import { useCallback, useRef, useState } from 'react'
import type { CitationView, PassageView, RetrievalMode } from '@/lib/api'
import { streamAnswer } from '@/lib/stream'

export interface Turn {
  id: string
  question: string
  answer: string
  citations: CitationView[]
  passages: PassageView[]
  refused: boolean
  streaming: boolean
  error: string | null
  traceId: string | null
  tokensPerSecond: number
  generationMs: number
}

function newTurn(question: string): Turn {
  return {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    question,
    answer: '',
    citations: [],
    passages: [],
    refused: false,
    streaming: true,
    error: null,
    traceId: null,
    tokensPerSecond: 0,
    generationMs: 0,
  }
}

/**
 * Conversation state driven by the SSE endpoint.
 *
 * The abort controller is the important part: without it, navigating away or asking a
 * second question leaves the first generation running on the server, which on a local
 * 7B model means the new question queues behind ~10 seconds of tokens nobody will read.
 */
export function useAsk() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [busy, setBusy] = useState(false)
  const abortRef = useRef<AbortController | null>(null)

  const update = useCallback((id: string, patch: Partial<Turn>) => {
    setTurns((current) =>
      current.map((turn) => (turn.id === id ? { ...turn, ...patch } : turn)),
    )
  }, [])

  const stop = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    setBusy(false)
    setTurns((current) =>
      current.map((turn) => (turn.streaming ? { ...turn, streaming: false } : turn)),
    )
  }, [])

  const ask = useCallback(
    async (question: string, mode: RetrievalMode, language: string) => {
      const trimmed = question.trim()
      if (!trimmed || busy) return

      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller

      const turn = newTurn(trimmed)
      setTurns((current) => [...current, turn])
      setBusy(true)

      try {
        await streamAnswer(
          { question: trimmed, mode, language },
          {
            onStart: (traceId) => update(turn.id, { traceId }),
            onSources: (passages) => update(turn.id, { passages }),
            onToken: (text) =>
              setTurns((current) =>
                current.map((item) =>
                  item.id === turn.id ? { ...item, answer: item.answer + text } : item,
                ),
              ),
            onCitations: (answer, citations) => update(turn.id, { answer, citations }),
            onDone: (payload) =>
              update(turn.id, {
                answer: payload.answer || undefined,
                citations: payload.citations,
                refused: payload.refused,
                streaming: false,
                tokensPerSecond: payload.tokens_per_second,
                generationMs: payload.generation_ms,
                traceId: payload.trace_id,
              }),
            onError: (detail) => update(turn.id, { error: detail, streaming: false }),
          },
          controller.signal,
        )
      } catch (error) {
        if (!controller.signal.aborted) {
          update(turn.id, {
            error: error instanceof Error ? error.message : String(error),
            streaming: false,
          })
        }
      } finally {
        if (abortRef.current === controller) abortRef.current = null
        setBusy(false)
      }
    },
    [busy, update],
  )

  const clear = useCallback(() => {
    stop()
    setTurns([])
  }, [stop])

  return { turns, busy, ask, stop, clear }
}
