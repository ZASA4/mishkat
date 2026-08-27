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

#: Okabe-Ito, verified rather than assumed: the palette validator reports all four
#: inside the lightness band, chroma >= 0.1, worst adjacent CVD separation ΔE 11.0
#: (deuteranopia) and normal-vision ΔE 24.2. The orange falls below 3:1 contrast against
#: the surface, which obliges visible relief — supplied here by a direct value label on
#: every bar and by the markdown table that ships beside the chart.
ARM_COLOURS = ("#0072B2", "#E69F00", "#009E73", "#D55E00")
#: Latency series. Distinct from the quality hues so the two panels never read as one
#: encoding, and separated from each other for the same CVD reason.
LATENCY_COLOURS = ("#56B4E9", "#CC79A7")
#: Short labels for the latency panel's x-axis. Splitting the full label on whitespace
#: produced "Hybrid" twice, which is worse than no label at all.
SHORT_LABELS = {
    "dense": "Dense",
    "bm25": "BM25",
    "hybrid": "Hybrid",
    "hybrid+rerank": "Hybrid\n+rerank",
}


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
    """Two panels: retrieval quality per arm, and what that quality costs in latency.

    The quality axis starts at zero and stays there. Every arm scores between 0.85 and
    1.00, so a zoomed axis would make the differences look dramatic — and a truncated
    *bar* axis is the textbook way to mislead, because a bar encodes magnitude by length.
    The differences are made legible honestly instead: a direct value label on every bar,
    and an explicit "+N pts Recall@1 vs dense" annotation over each arm, which states the
    lift as a number rather than implying it with geometry.
    """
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
        1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [2.3, 1]}
    )

    width = 0.2
    positions = range(len(labels))
    for index, (name, values) in enumerate(metrics):
        offsets = [position + (index - 1.5) * width for position in positions]
        bars = quality.bar(
            offsets,
            values,
            width * 0.92,  # a 2px-equivalent gap between adjacent fills
            label=name,
            color=ARM_COLOURS[index],
            edgecolor="white",
            linewidth=0.8,
        )
        quality.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=1.5, color="#3c4854")

    # The headline, stated rather than implied by geometry.
    baseline_recall = results.arms[0].recall_at_1 if results.arms else 0.0
    for position, arm in enumerate(results.arms):
        lift = (arm.recall_at_1 - baseline_recall) * 100
        text = "baseline" if position == 0 else f"{lift:+.1f} pts"
        quality.text(
            position,
            1.075,
            text,
            ha="center",
            fontsize=9,
            fontweight="bold" if position == len(results.arms) - 1 else "normal",
            color="#14202e" if position else "#5c6b7a",
        )

    quality.set_xticks(list(positions))
    quality.set_xticklabels(labels, fontsize=9.5, color="#3c4854")
    quality.set_ylim(0, 1.16)
    quality.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    quality.set_ylabel("score", fontsize=9.5, color="#3c4854")
    quality.set_title(
        "Retrieval quality by configuration", fontsize=12.5, fontweight="bold", pad=26
    )
    quality.legend(
        frameon=False, ncols=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.10)
    )
    quality.grid(axis="y", alpha=0.22, linewidth=0.6)
    quality.set_axisbelow(True)
    for spine in ("top", "right"):
        quality.spines[spine].set_visible(False)

    short = [SHORT_LABELS.get(arm.mode, arm.mode) for arm in results.arms]
    p50 = [arm.latency_p50_ms for arm in results.arms]
    p95 = [arm.latency_p95_ms for arm in results.arms]
    for offset, values, name, colour in (
        (-0.19, p50, "p50", LATENCY_COLOURS[0]),
        (0.19, p95, "p95", LATENCY_COLOURS[1]),
    ):
        bars = latency.bar(
            [position + offset for position in positions],
            values,
            0.34,
            label=name,
            color=colour,
            edgecolor="white",
            linewidth=0.8,
        )
        latency.bar_label(bars, fmt="%.0f", fontsize=7.5, padding=2, color="#3c4854")

    latency.set_xticks(list(positions))
    latency.set_xticklabels(short, fontsize=9.5, color="#3c4854")
    latency.set_yscale("log")
    latency.set_ylim(top=max(p95) * 4 if p95 else 10)
    latency.set_ylabel("retrieval latency (ms, log scale)", fontsize=9.5, color="#3c4854")
    latency.set_title("What that quality costs", fontsize=12.5, fontweight="bold", pad=26)
    latency.legend(frameon=False, fontsize=9, loc="upper left")
    latency.grid(axis="y", alpha=0.22, linewidth=0.6)
    latency.set_axisbelow(True)
    for spine in ("top", "right"):
        latency.spines[spine].set_visible(False)

    machine = results.machine
    counts = results.dataset_counts
    figure.suptitle(
        f"Mishkat retrieval ablation — {counts.get('answerable', 0)} questions "
        f"({counts.get('ar', 0)} ar / {counts.get('en', 0)} en), "
        f"{results.corpus_chunks} chunks, {machine.get('processor', 'unknown machine')}",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, facecolor="white")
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
        *(
            [
                f"[yellow]skipped          {results.skipped_questions} question(s) — "
                f"gold chunk not in the index[/yellow]"
            ]
            if results.skipped_questions
            else []
        ),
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
        f"peak memory      {systems.get('peak_process_total_mb', 0):.0f} MB process+accelerator "
        f"(RSS {systems.get('peak_rss_mb', 0):.0f} MB + Metal/CUDA "
        f"{systems.get('peak_accelerator_mb', 0):.0f} MB) · "
        f"system-wide {systems.get('peak_system_memory_gb', 0):.1f} GB",
        f"index build      {systems.get('index_build_seconds', 0):.1f} s for "
        f"{systems.get('index_chunk_count', 0)} chunks",
        f"generation       {systems.get('tokens_per_second', 0):.1f} tok/s "
        f"({systems.get('llm_model', 'n/a')})",
        f"machine          {machine.get('processor', '?')} · "
        f"{machine.get('total_memory_gb', '?')} GB · device {machine.get('device', '?')}",
        f"wall clock       {systems.get('wall_clock_seconds', 0):.1f} s",
    ]
    return "\n".join(lines)


def format_diff(diffs: list[BaselineDiff], *, skipped: int = 0, baseline_skipped: int = 0) -> str:
    """The baseline comparison table.

    A change in how many questions were skipped is reported first, because it means the
    two runs did not score the same benchmark and every delta below is suspect.
    """
    lines = []
    if skipped != baseline_skipped:
        lines += [
            f"⚠ this run skipped {skipped} question(s), the baseline skipped "
            f"{baseline_skipped} — the two runs scored different question sets, so the "
            "deltas below are not a like-for-like comparison",
            "",
        ]
    lines += [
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
