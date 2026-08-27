/**
 * The committed evaluation results, imported directly from the repository.
 *
 * The Metrics page renders *these files*, not a transcription of them. If someone
 * re-runs `make eval` the page changes with it, and there is no copy that can quietly
 * disagree with the JSON — the same guarantee `scripts/check_benchmarks.py` enforces
 * for the README.
 */
import ablationJson from '@benchmarks/ablation.json'
import baselineJson from '@results/baseline.json'

export interface AblationArm {
  mode: string
  label: string
  recall_at_1: number
  recall_at_3: number
  recall_at_5: number
  recall_at_10: number
  mrr: number
  ndcg_at_10: number
  ndcg_ar: number
  ndcg_en: number
  latency_p50_ms: number
  latency_p95_ms: number
  misses: number
}

export interface AblationResults {
  run_at: string
  dataset: string
  dataset_counts: Record<string, number>
  corpus_chunks: number
  embedding_model: string
  reranker_model: string
  machine: Record<string, string | number>
  arms: AblationArm[]
}

export interface EvalResults {
  run_at: string
  dataset: string
  dataset_counts: Record<string, number>
  dataset_mean_ambiguity: number
  mode: string
  answer_sample_size: number
  retrieval: {
    queries: number
    recall: Record<string, number>
    mrr: number
    ndcg_at_10: number
    misses: number
    latency_ms: Record<string, number>
    by_language: Record<string, Record<string, number>>
  }
  answers: {
    answered: number
    groundedness: number
    citation_precision: number
    citation_recall: number
    refusal_accuracy: number
    false_refusals: number
    correct_refusals: number
    unanswerable_total: number
    hallucinations: number
    derived_citation_share: number
    tokens_per_second: number
    by_language: Record<string, Record<string, number>>
  }
  systems: {
    machine: Record<string, string | number>
    peak_rss_mb: number
    peak_accelerator_mb: number
    peak_process_total_mb: number
    peak_system_memory_gb: number
    index_build_seconds: number
    index_chunk_count: number
    embedding_model: string
    llm_model: string
    stage_latency_ms: Record<string, Record<string, number>>
    tokens_per_second: number
    wall_clock_seconds: number
  }
}

export const ablation = ablationJson as unknown as AblationResults
export const evaluation = baselineJson as unknown as EvalResults
