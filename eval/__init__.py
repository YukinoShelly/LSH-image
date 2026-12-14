"""Evaluation layer (member A's deliverables).

Handbook v3.0 section 11 assigns this package to A:

* ``metrics``      - A-7: AP / mAP / Recall@k / candidate rate / P-R / mean-std
* ``brute_force``  - A-6: the shared ground truth of contract 16.4

``spark_metrics`` belongs to B and is not implemented here. Nothing in this
package may import PySpark: the baseline has to stay an independent reference,
and A's unit tests must run without starting Spark.
"""

from .metrics import (
    average_precision,
    candidate_rate,
    mean_ap,
    mean_average_precision,
    mean_std,
    pr_curve,
    precision_at_k,
    recall_at_k,
)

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
