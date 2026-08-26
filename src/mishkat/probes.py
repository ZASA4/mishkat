"""Probe queries used to sanity-check retrieval against the sample corpus.

Five Arabic and five English questions, each with the lecture that should answer it.
They are not the evaluation set — that lives in ``evals/datasets/`` and is far larger —
but they are what `make retrieve` prints, so a broken retriever is visible in one
command rather than one eval run.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Probe:
    """A probe query and the source file expected to answer it."""

    query: str
    language: str
    expect_in_path: str


PROBES: tuple[Probe, ...] = (
    # --- English -----------------------------------------------------------------
    Probe("What is the difference between L1 and L2 regularisation?", "en", "intro_to_machine"),
    Probe("Why divide by the square root of d_k in attention?", "en", "transformers_and_attention"),
    Probe("What are the default beta values for the Adam optimiser?", "en", "linear_models"),
    Probe("How does reciprocal rank fusion combine retrievers?", "en", "retrieval_augmented"),
    Probe("What does out-of-bag error estimate in a random forest?", "en", "trees_and_ensembles"),
    # --- Arabic ------------------------------------------------------------------
    Probe("ما الفرق بين الانحياز والتباين؟", "ar", "muqaddima_fi_taallum"),
    Probe("لماذا نقسم على الجذر التربيعي لبعد المفتاح في الانتباه؟", "ar", "almuhawwilat"),
    Probe("ما هي مشكلة تلاشي التدرّج وكيف تعالج؟", "ar", "alshabakat_alasabiya"),
    Probe("كيف نختار عدد العناقيد في خوارزمية المتوسطات-ك؟", "ar", "altaallum_ghayr"),
    Probe("لماذا يجب تطبيع النص العربي قبل الفهرسة؟", "ar", "muaalajat_allugha"),
)
