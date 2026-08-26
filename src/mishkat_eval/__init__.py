"""mishkat-eval — the evaluation harness for the Mishkat retrieval and answer pipeline."""

from mishkat_eval.answer_metrics import (
    AnswerOutcome,
    AnswerReport,
    citation_precision,
    groundedness,
    score_answers,
)
from mishkat_eval.dataset import (
    GoldenDataset,
    GoldenRecord,
    QuestionKind,
    check_integrity,
)
from mishkat_eval.retrieval_metrics import (
    QueryOutcome,
    RetrievalReport,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    score_retrieval,
)
from mishkat_eval.runner import EvalResults, Evaluator, diff_against_baseline

__version__ = "1.0.0"

__all__ = [
    "AnswerOutcome",
    "AnswerReport",
    "EvalResults",
    "Evaluator",
    "GoldenDataset",
    "GoldenRecord",
    "QueryOutcome",
    "QuestionKind",
    "RetrievalReport",
    "check_integrity",
    "citation_precision",
    "diff_against_baseline",
    "groundedness",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "recall_at_k",
    "score_answers",
    "score_retrieval",
]
