"""Evaluation layer.

Handbook section 10 keeps three things here: the brute-force baseline that
produces ground truth (``brute_force``), the metric definitions (``metrics``)
and, later, the Spark metric collection (``spark_metrics``).

Nothing in this package may depend on Spark: the baseline runs with NumPy so the
LSH results always have something independent to be compared against.
"""

from .metrics import (
    average_precision,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)

__all__ = [
    "average_precision",
    "mean_average_precision",
    "precision_at_k",
    "recall_at_k",
]
