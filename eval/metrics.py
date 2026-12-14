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

import numpy as np

__all__ = [
    "average_precision",
    "candidate_rate",
    "mean_ap",
    "mean_average_precision",
    "mean_std",
    "pr_curve",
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


# ---------------------------------------------------------------------------
# Contract names (handbook v3.0, task A-7)
# ---------------------------------------------------------------------------


def mean_ap(rankings: Iterable[Sequence], positives: Iterable[Iterable]) -> float:
    """Contract A-7: alias of :func:`mean_average_precision`."""
    return mean_average_precision(rankings, positives)


def candidate_rate(cand_counts, n_db: int) -> float:
    """Contract A-7: mean candidates per query divided by the library size.

    ``cand_counts`` is one candidate count per query (LSH candidates before
    reranking). The handbook target is <= 5% once the library reaches 50k.
    """
    if int(n_db) <= 0:
        raise ValueError("n_db must be positive")
    counts = np.asarray(cand_counts, dtype=np.float64).ravel()
    if counts.size == 0:
        raise ValueError("at least one query is required")
    if np.any(counts < 0):
        raise ValueError("candidate counts must be non-negative")
    return float(counts.mean() / int(n_db))


def pr_curve(scores, labels, taus) -> dict:
    """Contract A-7: precision/recall sweep for near-duplicate thresholds.

    ``scores`` and ``labels`` are aligned per *pair* (score of the pair, 1 if it
    is a true duplicate). ``taus`` are similarity thresholds: a pair is accepted
    when ``score >= tau``. Returns the per-threshold curve plus ``max_recall_at_095``
    (the largest recall at precision >= 0.95) and the best-F1 threshold, which is
    exactly what handbook 8.2 asks the near-duplicate experiment to report.
    """
    score_array = np.asarray(scores, dtype=np.float64).ravel()
    label_array = np.asarray(labels, dtype=np.int64).ravel()
    if score_array.size == 0 or score_array.shape != label_array.shape:
        raise ValueError("scores and labels must be non-empty and aligned")
    if not np.all(np.isin(label_array, (0, 1))):
        raise ValueError("labels must be 0 or 1")
    thresholds = [float(tau) for tau in np.asarray(taus, dtype=np.float64).ravel()]
    if not thresholds:
        raise ValueError("at least one threshold is required")

    positives = int(label_array.sum())
    curve: list[dict] = []
    best_f1 = {"tau": None, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    recall_at_095 = 0.0
    for tau in thresholds:
        accepted = score_array >= tau
        true_positive = int(np.count_nonzero(accepted & (label_array == 1)))
        predicted = int(np.count_nonzero(accepted))
        precision = true_positive / predicted if predicted else 1.0
        recall = true_positive / positives if positives else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        curve.append(
            {"tau": tau, "precision": precision, "recall": recall, "f1": f1,
             "predicted_pairs": predicted}
        )
        if precision >= 0.95:
            recall_at_095 = max(recall_at_095, recall)
        if f1 > best_f1["f1"]:
            best_f1 = {"tau": tau, "f1": f1, "precision": precision, "recall": recall}

    return {
        "curve": curve,
        "max_recall_at_precision_095": recall_at_095,
        "best_f1": best_f1,
        "positives": positives,
        "pairs": int(score_array.size),
    }


def mean_std(values) -> tuple[float, float]:
    """Contract A-7: mean and sample standard deviation, for the 5-seed runs of E9."""
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        raise ValueError("at least one value is required")
    if array.size == 1:
        return float(array[0]), 0.0
    return float(array.mean()), float(array.std(ddof=1))
