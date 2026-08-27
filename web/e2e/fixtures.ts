import type { Page } from '@playwright/test'

export const HEALTH = {
  status: 'ok',
  version: '1.0.0',
  index_ready: true,
  index_detail: '71 chunks from 17 documents, built with BAAI/bge-m3',
  llm_ready: true,
  llm_detail: 'Ollama at http://localhost:11434',
  llm_provider: 'ollama',
  embedding_model: 'BAAI/bge-m3',
  rerank_enabled: true,
  device: 'mps',
}

export const LIBRARY = {
  documents: [
    {
      doc_id: 'd1',
      title: 'Transformers and the Attention Mechanism',
      source_path: 'sample_docs/04_transformers_and_attention.md',
      source_name: '04_transformers_and_attention.md',
      source_kind: 'markdown',
      language: 'en',
      units: 5,
      chunks: 5,
      used_ocr: false,
    },
    {
      doc_id: 'd2',
      title: 'معالجة اللغة العربية الطبيعية',
      source_path: 'sample_docs/09_muaalajat_allugha_alarabiya.pdf',
      source_name: '09_muaalajat_allugha_alarabiya.pdf',
      source_kind: 'pdf',
      language: 'ar',
      units: 2,
      chunks: 2,
      used_ocr: true,
    },
  ],
  chunk_count: 71,
  document_count: 17,
  embedding_model: 'BAAI/bge-m3',
  embedding_dimension: 1024,
  built_at: '2026-08-27T09:00:00Z',
  build_seconds: 52.3,
  language_counts: { en: 36, ar: 35 },
}

const CITATION = {
  marker: 1,
  chunk_id: 'c1',
  doc_id: 'd1',
  title: 'Transformers and the Attention Mechanism',
  source_path: 'sample_docs/04_transformers_and_attention.md',
  source_name: '04_transformers_and_attention.md',
  source_kind: 'markdown',
  locator: {
    kind: 'section',
    label: 'Scaled dot-product attention',
    label_ar: 'Scaled dot-product attention',
    page: null,
    slide: null,
    start_seconds: null,
    end_seconds: null,
    anchor: 'Scaled dot-product attention',
  },
  quote:
    'The division by the square root of d_k is not cosmetic: without it the dot products grow with dimension, the softmax saturates, and the gradient vanishes.',
  char_start: 114,
  char_end: 408,
  score: 0.997,
  derived: false,
}

const PASSAGE = {
  chunk_id: 'c1',
  doc_id: 'd1',
  title: 'Transformers and the Attention Mechanism',
  source_path: 'sample_docs/04_transformers_and_attention.md',
  source_name: '04_transformers_and_attention.md',
  source_kind: 'markdown',
  locator: CITATION.locator,
  text: 'Scaled dot-product attention computes the softmax of Q times K transpose divided by the square root of d_k.',
  heading_trail: 'Transformers › Scaled dot-product attention',
  language: 'en',
  score: 0.997,
  rank: 1,
  dense_rank: 2,
  lexical_rank: 1,
}

function sse(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
}

/** An answer stream that exercises every event type the client handles. */
export function answerStream(tokens: string[], refused = false): string {
  const answer = tokens.join('')
  return [
    sse('start', { trace_id: 'e2etrace0000abcd' }),
    sse('sources', { passages: [PASSAGE] }),
    ...tokens.map((text) => sse('token', { text })),
    sse('citations', { answer, citations: refused ? [] : [CITATION] }),
    sse('done', {
      answer,
      refused,
      trace_id: 'e2etrace0000abcd',
      citations: refused ? [] : [CITATION],
      completion_tokens: 33,
      generation_ms: 7583.3,
      tokens_per_second: 4.35,
    }),
  ].join('')
}

/** Install deterministic API routes so the suite never needs a backend. */
export async function mockApi(page: Page, options: { refused?: boolean } = {}): Promise<void> {
  await page.route('**/health', (route) => route.fulfill({ json: HEALTH }))
  await page.route('**/api/library', (route) => route.fulfill({ json: LIBRARY }))
  await page.route('**/api/search', (route) =>
    route.fulfill({ json: { query: 'x', mode: 'hybrid', passages: [PASSAGE], elapsed_ms: 41 } }),
  )
  await page.route('**/api/source*', (route) =>
    route.fulfill({ contentType: 'text/markdown', body: '# source file' }),
  )
  await page.route('**/api/ask/stream', (route) =>
    route.fulfill({
      status: 200,
      headers: { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' },
      body: options.refused
        ? answerStream(
            ['The provided course material does not contain enough information to answer this question.'],
            true,
          )
        : answerStream([
            'The division by the square root of ',
            'd_k prevents the dot products from ',
            'growing with dimension. [1]',
          ]),
    }),
  )
}
