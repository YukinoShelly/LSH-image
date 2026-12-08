"""Retrieval metrics, following handbook section 8.2 exactly.

The definitions have to match the handbook so the numbers are comparable with
the literature and with each other:

* ``average_precision`` counts a positive that never entered the candidate list
  as contributing zero, and divides by the number of positives -- so a shorter
  candidate list can only lower AP, never raise it.
* ``recall_at_k`` is ``|candidates ∩ ground truth| / k`` at the LSH layer
  (handbook 8.2), i.e. the denominator is the k of the brute-force list, not the
  number of candidates returned.

The module is pure Python on purpose: it takes sequences of hashable ids, so the
same functions serve the NumPy brute-force baseline, the Spark job and the tests.
"""

from __future__ import annotations

from typing import Iterable, Sequence

__all__ = [
    "average_precision",
    "mean_average_precision",
    "precision_at_k",
    "recall_at_k",
]


def average_precision(ranked_ids: Sequence, positives: Iterable) -> float:
    """Interpolated-free AP: ``sum_{hit} (rank of hit-th positive) / rank``.

    ``ranked_ids`` is ordered best first and must already exclude the query
    itself; positives missing from the list contribute nothing.
    """
    positive_set = set(positives)
    if not positive_set:
        raise ValueError("a query needs at least one positive to score AP")
    hits = 0
    total = 0.0
    for rank, image_id in enumerate(ranked_ids, start=1):
        if image_id in positive_set:
            hits += 1
            total += hits / rank
    return total / len(positive_set)


def mean_average_precision(rankings: Iterable[Sequence], positives: Iterable[Iterable]) -> float:
    """Mean of :func:`average_precision` over queries (best first per query)."""
    scores = [
        average_precision(ranked, positive)
        for ranked, positive in zip(rankings, positives)
    ]
    if not scores:
        raise ValueError("at least one query is required")
    return sum(scores) / len(scores)


def recall_at_k(ranked_ids: Sequence, positives: Iterable, k: int) -> float:
    """``|candidates ∩ ground truth| / k`` for the first ``k`` results."""
    if k <= 0:
        raise ValueError("k must be positive")
    positive_set = set(positives)
    if not positive_set:
        raise ValueError("a query needs at least one positive to score recall")
    hit = sum(1 for image_id in list(ranked_ids)[:k] if image_id in positive_set)
    return hit / k


def precision_at_k(ranked_ids: Sequence, positives: Iterable, k: int) -> float:
    """``|candidates ∩ ground truth| / min(k, len(ranked))``, for near-duplicate P-R."""
    if k <= 0:
        raise ValueError("k must be positive")
    positive_set = set(positives)
    top = list(ranked_ids)[:k]
    if not top:
        return 0.0
    hit = sum(1 for image_id in top if image_id in positive_set)
    return hit / len(top)
