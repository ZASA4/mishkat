import { useAppState } from '@/hooks/app-state-context'
import { ablation, evaluation } from '@/lib/eval-data'
import { Badge, Card, CardContent, CardHeader, CardTitle } from '@/components/ui/primitives'
import { cn, formatMs } from '@/lib/utils'

/** Okabe-Ito, the same four hues the committed chart uses, so the two agree on sight. */
const METRIC_COLOURS = ['#0072B2', '#E69F00', '#009E73', '#D55E00'] as const

function Stat({
  label,
  value,
  detail,
  tone = 'neutral',
}: {
  label: string
  value: string
  detail?: string
  tone?: 'neutral' | 'good' | 'warn'
}) {
  return (
    <Card className="p-3">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p
        className={cn(
          'mt-1 text-2xl font-semibold tabular-nums',
          tone === 'good' && 'text-emerald-600 dark:text-emerald-400',
          tone === 'warn' && 'text-amber-600 dark:text-amber-400',
        )}
      >
        {value}
      </p>
      {detail ? <p className="mt-0.5 text-xs text-muted-foreground">{detail}</p> : null}
    </Card>
  )
}

/**
 * A horizontal bar. Position and length both start at zero — these are magnitudes in a
 * narrow band, and a truncated bar axis is the standard way to make a small difference
 * look large. The exact value is printed beside every bar instead.
 */
function Bar({ value, colour, label }: { value: number; colour: string; label: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className="w-20 shrink-0 text-xs text-muted-foreground">{label}</span>
      <div className="h-3 flex-1 overflow-hidden rounded-full bg-muted">
        <div
          className="h-full rounded-full transition-[width] duration-500"
          style={{ width: `${Math.max(value, 0) * 100}%`, backgroundColor: colour }}
        />
      </div>
      <span className="w-12 shrink-0 text-end text-xs tabular-nums">{value.toFixed(3)}</span>
    </div>
  )
}

export function MetricsPage() {
  const { t } = useAppState()
  const { retrieval, answers, systems } = evaluation
  const best = ablation.arms.reduce((winner, arm) =>
    arm.ndcg_at_10 > winner.ndcg_at_10 ? arm : winner,
  )
  const baseline = ablation.arms[0]
  const lift = baseline ? (best.recall_at_1 - baseline.recall_at_1) * 100 : 0

  return (
    <div className="space-y-6 overflow-y-auto scrollbar-thin p-4">
      <header>
        <h2 className="text-lg font-semibold">{t('metrics')}</h2>
        <p className="mt-1 text-sm text-muted-foreground">{t('benchmarks')}</p>
        <div className="mt-2 flex flex-wrap gap-1.5">
          <Badge tone="neutral">{ablation.dataset}</Badge>
          <Badge tone="neutral">
            {evaluation.dataset_counts.answerable} questions
          </Badge>
          <Badge tone="neutral">{ablation.corpus_chunks} chunks</Badge>
          <Badge tone="accent">{String(systems.machine.processor ?? '')}</Badge>
          <Badge tone="neutral">{new Date(evaluation.run_at).toISOString().slice(0, 10)}</Badge>
        </div>
      </header>

      <section className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label="nDCG@10"
          value={retrieval.ndcg_at_10.toFixed(3)}
          detail={`${retrieval.queries} queries · ${retrieval.misses} misses`}
          tone="good"
        />
        <Stat
          label="Recall@1"
          value={(retrieval.recall['@1'] ?? 0).toFixed(3)}
          detail={`+${lift.toFixed(1)} pts vs dense-only`}
          tone="good"
        />
        <Stat
          label="Refusal accuracy"
          value={answers.refusal_accuracy.toFixed(3)}
          detail={`${answers.correct_refusals}/${answers.unanswerable_total} · ${answers.false_refusals} false refusals`}
          tone="good"
        />
        <Stat
          label="Citation precision"
          value={answers.citation_precision.toFixed(3)}
          detail="the weakest number here, and the honest one"
          tone="warn"
        />
      </section>

      <section>
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Retrieval ablation</CardTitle>
            <p className="text-xs text-muted-foreground">
              Four configurations, the same questions, the same code path.
            </p>
          </CardHeader>
          <CardContent className="space-y-4">
            {ablation.arms.map((arm, index) => (
              <div key={arm.mode} className="space-y-1.5">
                <div className="flex items-baseline justify-between gap-2">
                  <p className="text-sm font-medium">{arm.label}</p>
                  <span className="text-xs tabular-nums text-muted-foreground">
                    {formatMs(arm.latency_p50_ms)} p50
                  </span>
                </div>
                <Bar
                  value={arm.recall_at_1}
                  colour={METRIC_COLOURS[index % METRIC_COLOURS.length] as string}
                  label="Recall@1"
                />
                <Bar
                  value={arm.ndcg_at_10}
                  colour={METRIC_COLOURS[index % METRIC_COLOURS.length] as string}
                  label="nDCG@10"
                />
              </div>
            ))}
          </CardContent>
        </Card>
      </section>

      <section className="grid gap-3 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Per language</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {Object.entries(retrieval.by_language).map(([code, stats]) => (
              <div key={code} className="space-y-1.5">
                <p className="text-sm font-medium">
                  {code === 'ar' ? t('arabic') : t('english')}{' '}
                  <span className="text-xs text-muted-foreground">
                    ({stats.queries} questions)
                  </span>
                </p>
                <Bar value={stats.ndcg_at_10 ?? 0} colour="#0072B2" label="nDCG@10" />
                <Bar value={stats.recall_at_1 ?? 0} colour="#009E73" label="Recall@1" />
              </div>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Answer quality</CardTitle>
            <p className="text-xs text-muted-foreground">
              Sample of {evaluation.answer_sample_size} · lexical, no LLM judge
            </p>
          </CardHeader>
          <CardContent className="space-y-1.5">
            <Bar value={answers.groundedness} colour="#0072B2" label="Grounded" />
            <Bar value={answers.citation_precision} colour="#D55E00" label="Cite prec." />
            <Bar value={answers.citation_recall} colour="#009E73" label="Cite recall" />
            <Bar value={answers.refusal_accuracy} colour="#E69F00" label="Refusal" />
          </CardContent>
        </Card>
      </section>

      <section>
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Latency by stage</CardTitle>
          </CardHeader>
          <CardContent>
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-xs text-muted-foreground">
                  <th className="py-1 text-start font-medium">stage</th>
                  <th className="py-1 text-end font-medium">p50</th>
                  <th className="py-1 text-end font-medium">p95</th>
                  <th className="py-1 text-end font-medium">calls</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(systems.stage_latency_ms).map(([stage, stats]) => (
                  <tr key={stage} className="border-b border-border/50 last:border-0">
                    <td className="py-1 font-mono text-xs">{stage}</td>
                    <td className="py-1 text-end tabular-nums">{formatMs(stats.p50 ?? 0)}</td>
                    <td className="py-1 text-end tabular-nums">{formatMs(stats.p95 ?? 0)}</td>
                    <td className="py-1 text-end tabular-nums text-muted-foreground">
                      {stats.calls ?? 0}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </section>

      <section className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label="Peak memory"
          value={`${(systems.peak_process_total_mb / 1024).toFixed(2)} GB`}
          detail={`${systems.peak_rss_mb.toFixed(0)} MB RSS + ${systems.peak_accelerator_mb.toFixed(0)} MB Metal`}
        />
        <Stat
          label="Index build"
          value={`${systems.index_build_seconds.toFixed(1)} s`}
          detail={`${systems.index_chunk_count} chunks`}
        />
        <Stat
          label="Generation"
          value={`${systems.tokens_per_second.toFixed(1)} tok/s`}
          detail={systems.llm_model}
        />
        <Stat
          label="Eval wall clock"
          value={`${systems.wall_clock_seconds.toFixed(0)} s`}
          detail={String(systems.machine.device ?? '')}
        />
      </section>
    </div>
  )
}
