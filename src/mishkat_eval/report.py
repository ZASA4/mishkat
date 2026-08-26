"""Rendering evaluation results: markdown tables and the benchmark chart.

The markdown table is what the README shows, so it is generated from the results file
rather than typed by hand — a README number that cannot be regenerated is a number
nobody trusts. The chart uses matplotlib with no seaborn and no styling packages, so it
renders identically on a machine that has only the base install.
"""

from __future__ import annotations

from pathlib import Path

from mishkat_eval.ablation import AblationResults
from mishkat_eval.runner import BaselineDiff, EvalResults

#: Colour-blind-safe palette (Okabe-Ito), so the chart is readable by everyone and in
#: greyscale print.
ARM_COLOURS = ("#0072B2", "#E69F00", "#009E73", "#D55E00")


def format_ablation_table(results: AblationResults) -> str:
    """The headline markdown table."""
    header = (
        "| Configuration | Recall@1 | Recall@3 | Recall@5 | nDCG@10 | MRR | "
        "nDCG@10 (ar) | nDCG@10 (en) | p50 latency | p95 latency |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    best_ndcg = max((arm.ndcg_at_10 for arm in results.arms), default=0.0)
    rows = []
    for arm in results.arms:
        emphasis = "**" if arm.ndcg_at_10 == best_ndcg else ""
        rows.append(
            f"| {emphasis}{arm.label}{emphasis} "
            f"| {arm.recall_at_1:.3f} | {arm.recall_at_3:.3f} | {arm.recall_at_5:.3f} "
            f"| {emphasis}{arm.ndcg_at_10:.3f}{emphasis} | {arm.mrr:.3f} "
            f"| {arm.ndcg_ar:.3f} | {arm.ndcg_en:.3f} "
            f"| {arm.latency_p50_ms:.0f} ms | {arm.latency_p95_ms:.0f} ms |"
        )
    return header + "\n".join(rows) + "\n"


def format_ablation_document(results: AblationResults) -> str:
    """The full committed benchmark page."""
    machine = results.machine
    counts = results.dataset_counts
    lines = [
        "# Retrieval ablation",
        "",
        "Four retrieval configurations over the same corpus, the same questions and the",
        "same code path — only the ablated component changes.",
        "",
        f"- **Dataset:** `{results.dataset}` — {counts.get('answerable', 0)} answerable "
        f"questions ({counts.get('ar', 0)} ar / {counts.get('en', 0)} en), "
        f"{counts.get('unanswerable', 0)} unanswerable",
        f"- **Corpus:** {results.corpus_chunks} chunks",
        f"- **Embeddings:** `{results.embedding_model}`",
        f"- **Reranker:** `{results.reranker_model}`",
        f"- **Machine:** {machine.get('processor', '?')} · "
        f"{machine.get('total_memory_gb', '?')} GB RAM · device `{machine.get('device', '?')}`",
        f"- **Run at:** {results.run_at:%Y-%m-%d %H:%M} UTC",
        "",
        format_ablation_table(results),
        "",
        "![Ablation chart](ablation.png)",
        "",
        "## How to read this",
        "",
        "Latency is retrieval only — it excludes generation, which dominates end-to-end",
        "time on a local 7B model. All four arms retrieve the same top-k; only the",
        "ordering differs, which is why Recall@10 moves far less than Recall@1.",
        "",
    ]

    best = results.best
    if best is not None:
        baseline = next((arm for arm in results.arms if arm.mode == "dense"), results.arms[0])
        gain = best.ndcg_at_10 - baseline.ndcg_at_10
        relative = (gain / baseline.ndcg_at_10 * 100) if baseline.ndcg_at_10 else 0.0
        lines += [
            f"**{best.label}** is the strongest arm at nDCG@10 = {best.ndcg_at_10:.3f}, "
            f"{gain:+.3f} ({relative:+.1f}%) against dense-only retrieval, "
            f"at {best.latency_p50_ms:.0f} ms p50 versus {baseline.latency_p50_ms:.0f} ms.",
            "",
        ]
    return "\n".join(lines)


def render_ablation_chart(results: AblationResults, path: Path) -> Path:
    """Grouped bars: retrieval quality per arm, with latency alongside."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [arm.label for arm in results.arms]
    metrics = (
        ("Recall@1", [arm.recall_at_1 for arm in results.arms]),
        ("Recall@5", [arm.recall_at_5 for arm in results.arms]),
        ("MRR", [arm.mrr for arm in results.arms]),
        ("nDCG@10", [arm.ndcg_at_10 for arm in results.arms]),
    )

    figure, (quality, latency) = plt.subplots(
        1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [2.2, 1]}
    )

    width = 0.2
    positions = range(len(labels))
    for index, (name, values) in enumerate(metrics):
        offsets = [position + (index - 1.5) * width for position in positions]
        bars = quality.bar(
            offsets, values, width, label=name, color=ARM_COLOURS[index], edgecolor="white"
        )
        quality.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=1.5)

    quality.set_xticks(list(positions))
    quality.set_xticklabels(labels, fontsize=9)
    quality.set_ylim(0, 1.12)
    quality.set_ylabel("score")
    quality.set_title("Retrieval quality by configuration", fontsize=12, fontweight="bold")
    quality.legend(frameon=False, ncols=4, fontsize=9, loc="upper center")
    quality.grid(axis="y", alpha=0.25, linewidth=0.6)
    quality.set_axisbelow(True)
    for spine in ("top", "right"):
        quality.spines[spine].set_visible(False)

    p50 = [arm.latency_p50_ms for arm in results.arms]
    p95 = [arm.latency_p95_ms for arm in results.arms]
    latency.bar(
        [position - 0.18 for position in positions],
        p50,
        0.36,
        label="p50",
        color="#56B4E9",
        edgecolor="white",
    )
    latency.bar(
        [position + 0.18 for position in positions],
        p95,
        0.36,
        label="p95",
        color="#CC79A7",
        edgecolor="white",
    )
    latency.set_xticks(list(positions))
    latency.set_xticklabels([label.split(" ")[0] for label in labels], fontsize=9)
    latency.set_yscale("log")
    latency.set_ylabel("latency (ms, log scale)")
    latency.set_title("Retrieval latency", fontsize=12, fontweight="bold")
    latency.legend(frameon=False, fontsize=9)
    latency.grid(axis="y", alpha=0.25, linewidth=0.6)
    latency.set_axisbelow(True)
    for spine in ("top", "right"):
        latency.spines[spine].set_visible(False)

    machine = results.machine
    figure.suptitle(
        f"Mishkat retrieval ablation — {results.dataset_counts.get('answerable', 0)} questions, "
        f"{results.corpus_chunks} chunks, {machine.get('processor', 'unknown machine')}",
        fontsize=13,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def format_eval_summary(results: EvalResults) -> str:
    """The human-readable summary `make eval` prints."""
    retrieval = results.retrieval
    answers = results.answers
    systems = results.systems
    recall = retrieval.get("recall", {})
    by_language = retrieval.get("by_language", {})

    lines = [
        f"dataset          {results.dataset} · {results.dataset_counts.get('answerable', 0)} "
        f"answerable + {results.dataset_counts.get('unanswerable', 0)} unanswerable",
        f"mode             {results.mode}",
        "",
        "retrieval",
        f"  Recall@1/3/5/10  {recall.get('@1', 0):.3f} / {recall.get('@3', 0):.3f} / "
        f"{recall.get('@5', 0):.3f} / {recall.get('@10', 0):.3f}",
        f"  MRR              {retrieval.get('mrr', 0):.3f}",
        f"  nDCG@10          {retrieval.get('ndcg_at_10', 0):.3f}",
        f"  misses           {retrieval.get('misses', 0)}",
    ]
    for language in sorted(by_language):
        stats = by_language[language]
        lines.append(
            f"  [{language}] nDCG@10 {stats.get('ndcg_at_10', 0):.3f} · "
            f"Recall@1 {stats.get('recall_at_1', 0):.3f} · "
            f"{int(stats.get('queries', 0))} questions"
        )

    if answers.get("answered"):
        lines += [
            "",
            f"answers (sample of {results.answer_sample_size})",
            f"  groundedness       {answers.get('groundedness', 0):.3f}",
            f"  citation precision {answers.get('citation_precision', 0):.3f}",
            f"  citation recall    {answers.get('citation_recall', 0):.3f}",
            f"  refusal accuracy   {answers.get('refusal_accuracy', 0):.3f} "
            f"({answers.get('correct_refusals', 0)}/{answers.get('unanswerable_total', 0)})",
            f"  false refusals     {answers.get('false_refusals', 0)} "
            f"({answers.get('false_refusal_rate', 0):.1%})",
            f"  derived citations  {answers.get('derived_citation_share', 0):.1%}",
        ]

    stage_latency = systems.get("stage_latency_ms", {})
    if stage_latency:
        lines += ["", "latency by stage (ms, p50 / p95)"]
        for stage, stats in stage_latency.items():
            lines.append(
                f"  {stage:<22} {stats.get('p50', 0):>8.1f} / {stats.get('p95', 0):>8.1f}"
                f"   ({int(stats.get('calls', 0))} calls)"
            )

    machine = systems.get("machine", {})
    lines += [
        "",
        f"peak RSS         {systems.get('peak_rss_mb', 0):.0f} MB "
        f"(baseline {systems.get('baseline_rss_mb', 0):.0f} MB)",
        f"index build      {systems.get('index_build_seconds', 0):.1f} s for "
        f"{systems.get('index_chunk_count', 0)} chunks",
        f"generation       {systems.get('tokens_per_second', 0):.1f} tok/s "
        f"({systems.get('llm_model', 'n/a')})",
        f"machine          {machine.get('processor', '?')} · "
        f"{machine.get('total_memory_gb', '?')} GB · device {machine.get('device', '?')}",
        f"wall clock       {systems.get('wall_clock_seconds', 0):.1f} s",
    ]
    return "\n".join(lines)


def format_diff(diffs: list[BaselineDiff]) -> str:
    """The baseline comparison table."""
    lines = [
        f"{'metric':<34} {'baseline':>10} {'current':>10} {'delta':>10} {'rel':>9}",
        "-" * 76,
    ]
    for diff in diffs:
        arrow = "▲" if diff.delta > 0 else ("▼" if diff.delta < 0 else "=")
        lines.append(
            f"{diff.metric:<34} {diff.baseline:>10.4f} {diff.current:>10.4f} "
            f"{diff.delta:>+10.4f} {diff.relative:>+8.1%} {arrow}"
        )
    return "\n".join(lines)
