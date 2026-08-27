#!/usr/bin/env python3
"""Verify that the benchmark numbers in README.md match the committed results.

A README number that nobody re-checks drifts the moment the eval is re-run, and a
portfolio project whose headline table disagrees with its own data is worse than one
with no table at all. This script re-derives every value in the `BENCHMARK:*` blocks
from `docs/benchmarks/ablation.json` and `evals/results/baseline.json` and fails if any
of them disagrees.

Run by `make lint` and by CI.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
ABLATION = ROOT / "docs" / "benchmarks" / "ablation.json"
RESULTS = ROOT / "evals" / "results" / "baseline.json"

#: How close a README figure must be to the source value. The tables round to three
#: decimals, so anything larger than half a unit in the last place is a real mismatch.
TOLERANCE = 0.0006


def block(name: str, text: str) -> str:
    """Extract a `<!-- BENCHMARK:NAME:START -->…END` region from the README."""
    match = re.search(
        rf"<!-- BENCHMARK:{name}:START -->(.*?)<!-- BENCHMARK:{name}:END -->",
        text,
        re.DOTALL,
    )
    if match is None:
        raise SystemExit(f"✗ README.md has no BENCHMARK:{name} block")
    return match.group(1)


def numbers_in(text: str) -> list[float]:
    """Every number in a markdown block, with thousands separators removed."""
    return [float(token.replace(",", "")) for token in re.findall(r"-?[\d,]+\.?\d*", text)]


def require(condition: bool, message: str, problems: list[str]) -> None:
    if not condition:
        problems.append(message)


def check_ablation(readme: str, problems: list[str]) -> None:
    data: dict[str, Any] = json.loads(ABLATION.read_text(encoding="utf-8"))
    table = block("ABLATION", readme)

    for arm in data["arms"]:
        row = next(
            (line for line in table.splitlines() if arm["label"] in line),
            None,
        )
        if row is None:
            problems.append(f"ablation: README has no row for {arm['label']!r}")
            continue
        found = numbers_in(row.split("|", 2)[2] if row.count("|") > 2 else row)
        for key in (
            "recall_at_1",
            "recall_at_3",
            "recall_at_5",
            "ndcg_at_10",
            "mrr",
            "ndcg_ar",
            "ndcg_en",
        ):
            expected = round(float(arm[key]), 3)
            require(
                any(abs(value - expected) < TOLERANCE for value in found),
                f"ablation/{arm['mode']}: {key} = {expected} is not in the README row",
                problems,
            )


def check_answers(readme: str, problems: list[str]) -> None:
    data: dict[str, Any] = json.loads(RESULTS.read_text(encoding="utf-8"))
    answers = data["answers"]
    table = block("ANSWERS", readme)
    found = numbers_in(table)

    for key in ("groundedness", "citation_precision", "citation_recall", "refusal_accuracy"):
        expected = round(float(answers[key]), 3)
        require(
            any(abs(value - expected) < TOLERANCE for value in found),
            f"answers: {key} = {expected} is not in the README table",
            problems,
        )
    require(
        str(answers["correct_refusals"]) in table and str(answers["unanswerable_total"]) in table,
        f"answers: refusal count {answers['correct_refusals']}/"
        f"{answers['unanswerable_total']} is not in the README table",
        problems,
    )


def check_systems(readme: str, problems: list[str]) -> None:
    data: dict[str, Any] = json.loads(RESULTS.read_text(encoding="utf-8"))
    systems = data["systems"]
    table = block("SYSTEMS", readme)
    found = numbers_in(table)

    peak = round(float(systems["peak_process_total_mb"]))
    require(
        any(abs(value - peak) < 1 for value in found),
        f"systems: peak memory {peak} MB is not in the README table",
        problems,
    )
    require(
        str(systems["index_chunk_count"]) in table,
        f"systems: chunk count {systems['index_chunk_count']} is not in the README table",
        problems,
    )
    tokens = round(float(systems["tokens_per_second"]), 1)
    require(
        any(abs(value - tokens) < 0.06 for value in found),
        f"systems: generation {tokens} tok/s is not in the README table",
        problems,
    )


def check_dataset_size(readme: str, problems: list[str]) -> None:
    data: dict[str, Any] = json.loads(RESULTS.read_text(encoding="utf-8"))
    counts = data["dataset_counts"]
    answerable = counts["answerable"]
    require(
        f"{answerable} questions" in readme or f"{answerable} answerable" in readme,
        f"README does not state the real question count ({answerable})",
        problems,
    )


def main() -> int:
    for path in (README, ABLATION, RESULTS):
        if not path.is_file():
            print(
                f"✗ {path.relative_to(ROOT)} is missing — run `make eval` and "
                "`make eval-ablation` before checking the README",
                file=sys.stderr,
            )
            return 1

    readme = README.read_text(encoding="utf-8")
    problems: list[str] = []
    check_ablation(readme, problems)
    check_answers(readme, problems)
    check_systems(readme, problems)
    check_dataset_size(readme, problems)

    if problems:
        print(f"✗ {len(problems)} README/benchmark mismatch(es):", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        print(
            "\n  The README must agree with the committed results. Re-run `make eval` "
            "and `make eval-ablation`, then update the tables.",
            file=sys.stderr,
        )
        return 1

    print("✓ README benchmark tables match the committed evaluation results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
