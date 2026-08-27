/**
 * The typed client for the Mishkat API.
 *
 * These types mirror `src/mishkat/api/schemas.py`. They are hand-written rather than
 * generated: the API surface is small, and a generated client would add a build step
 * for something a reader can check by eye against the Python file.
 */

export type Language = 'ar' | 'en' | 'mixed' | 'unknown'
export type RetrievalMode = 'dense' | 'bm25' | 'hybrid' | 'hybrid+rerank'

export interface LocatorView {
  kind: 'page' | 'slide' | 'timestamp' | 'section'
  label: string
  label_ar: string
  page: number | null
  slide: number | null
  start_seconds: number | null
  end_seconds: number | null
  anchor: string | null
}

export interface CitationView {
  marker: number
  chunk_id: string
  doc_id: string
  title: string
  source_path: string
  source_name: string
  source_kind: string
  locator: LocatorView
  quote: string
  char_start: number
  char_end: number
  score: number
  derived: boolean
}

export interface PassageView {
  chunk_id: string
  doc_id: string
  title: string
  source_path: string
  source_name: string
  source_kind: string
  locator: LocatorView
  text: string
  heading_trail: string
  language: Language
  score: number
  rank: number
  dense_rank: number | null
  lexical_rank: number | null
}

export interface DocumentView {
  doc_id: string
  title: string
  source_path: string
  source_name: string
  source_kind: string
  language: Language
  units: number
  chunks: number
  used_ocr: boolean
}

export interface LibraryResponse {
  documents: DocumentView[]
  chunk_count: number
  document_count: number
  embedding_model: string
  embedding_dimension: number
  built_at: string
  build_seconds: number
  language_counts: Record<string, number>
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  version: string
  index_ready: boolean
  index_detail: string
  llm_ready: boolean
  llm_detail: string
  llm_provider: string
  embedding_model: string
  rerank_enabled: boolean
  device: string
}

export interface Flashcard {
  card_id: string
  front: string
  back: string
  language: Language
  deck: string
  tags: string[]
  source_path: string
  source_title: string
  locator_label: string
  chunk_id: string
}

export interface QuizChoice {
  key: string
  text: string
}

export interface QuizQuestion {
  question_id: string
  kind: 'mcq' | 'short'
  prompt: string
  choices: QuizChoice[]
  correct_key: string | null
  reference_answer: string
  explanation: string
  language: Language
  source_path: string
  source_title: string
  locator_label: string
  chunk_id: string
}

export interface Quiz {
  quiz_id: string
  topic: string
  language: Language
  questions: QuizQuestion[]
  created_at: string
}

export interface GradedResponse {
  question_id: string
  correct: boolean
  score: number
  feedback: string
  expected: string
  submitted: string
  matched_keywords: string[]
  missing_keywords: string[]
}

export interface QuizResult {
  quiz_id: string
  responses: GradedResponse[]
  score: number
  correct_count: number
  total_count: number
}

export interface MindMap {
  topic: string
  mermaid: string
  language: Language
  citations: CitationView[]
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly traceId: string | null = null,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  const traceId = response.headers.get('X-Trace-Id')
  if (!response.ok) {
    // FastAPI puts the useful message in `detail`; falling back to statusText alone
    // produces "Unprocessable Entity", which tells a user nothing actionable.
    let detail = response.statusText
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === 'string') detail = body.detail
      else if (body.detail) detail = JSON.stringify(body.detail)
    } catch {
      // A non-JSON error body is expected for 502s from a proxy; keep statusText.
    }
    throw new ApiError(detail, response.status, traceId)
  }
  return (await response.json()) as T
}

export const api = {
  health: () => request<HealthResponse>('/health'),
  library: () => request<LibraryResponse>('/api/library'),

  search: (query: string, mode: RetrievalMode = 'hybrid', language = '', topK = 10) =>
    request<{ query: string; mode: string; passages: PassageView[]; elapsed_ms: number }>(
      '/api/search',
      { method: 'POST', body: JSON.stringify({ query, mode, language, top_k: topK }) },
    ),

  flashcards: (topic: string, limit = 10, language = '') =>
    request<{ topic: string; deck: string; cards: Flashcard[]; trace_id: string | null }>(
      '/api/study/flashcards',
      { method: 'POST', body: JSON.stringify({ topic, limit, language }) },
    ),

  quiz: (topic: string, mcqCount = 4, shortCount = 2, language = '') =>
    request<{ quiz: Quiz; trace_id: string | null }>('/api/study/quiz', {
      method: 'POST',
      body: JSON.stringify({ topic, mcq_count: mcqCount, short_count: shortCount, language }),
    }),

  gradeQuiz: (quiz: Quiz, answers: Record<string, string>) =>
    request<QuizResult>('/api/study/quiz/grade', {
      method: 'POST',
      body: JSON.stringify({ quiz, answers }),
    }),

  mindmap: (topic: string, language = '') =>
    request<MindMap>('/api/study/mindmap', {
      method: 'POST',
      body: JSON.stringify({ topic, language }),
    }),

  sourceUrl: (sourcePath: string) => `/api/source?path=${encodeURIComponent(sourcePath)}`,
}
