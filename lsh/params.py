"""Closed-form predictions for the AND-OR banding framework.

Handbook section 6.1 gives the banding model and section 6.2 turns it into the
two numbers the project has to predict before measuring anything:

    p(s)        = 1 - theta / pi          bit-collision probability, theta = arccos(s)
    p^r                                  all r bits of a band agree (AND)
    1 - (1 - p^r)^b                      any band agrees, so the pair becomes a
                                         candidate (OR)

The theoretical recall and candidate rate are the expectations of that last
expression over two cosine distributions: the true neighbours (``F_pos``) and
all pairs (``F_all``). Both come from the brute-force run on the S tier, and the
gap between prediction and measurement is what experiment E2 reports.
"""

from __future__ import annotations

from numbers import Real
import numpy as np

__all__ = [
    "HANDBOOK_BANDS_GRID",
    "HANDBOOK_ROWS_GRID",
    "simhash_bit_collision",
    "band_candidate_probability",
    "approximate_threshold",
    "theoretical_recall",
    "theoretical_candidate_rate",
    "grid_search",
]

# The grid the handbook searches in section 6.2.
HANDBOOK_BANDS_GRID = (16, 32, 64, 128)
HANDBOOK_ROWS_GRID = (8, 10, 12, 14)


def _cosines(cosines) -> np.ndarray:
    values = np.asarray(cosines, dtype=np.float64)
    if values.size == 0:
        raise ValueError("at least one cosine is required")
    if not np.all(np.isfinite(values)):
        raise ValueError("cosines must be finite")
    if np.any(np.abs(values) > 1.0 + 1e-9):
        raise ValueError("cosines must lie in [-1, 1]")
    return np.clip(values, -1.0, 1.0)


def _check_banding(bands: int, rows: int) -> None:
    for name, value in (("bands", bands), ("rows", rows)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")


def simhash_bit_collision(cosines):
    """``P[h(x) = h(y)] = 1 - theta / pi`` for one random hyperplane (6.2)."""
    return 1.0 - np.arccos(_cosines(cosines)) / np.pi


def band_candidate_probability(cosines, bands: int, rows: int):
    """``P_cand(s) = 1 - (1 - p(s)^r)^b`` -- chance that s survives the bands."""
    _check_banding(bands, rows)
    collision = simhash_bit_collision(cosines)
    return 1.0 - (1.0 - collision ** int(rows)) ** int(bands)


def approximate_threshold(bands: int, rows: int) -> float:
    """Sigmoid cross-over ``t ~ (1 / b) ** (1 / r)`` of handbook 6.1."""
    _check_banding(bands, rows)
    return float((1.0 / int(bands)) ** (1.0 / int(rows)))


def theoretical_recall(positive_cosines, bands: int, rows: int) -> float:
    """``R_hat``: mean candidate probability over the true-neighbour cosines."""
    return float(np.mean(band_candidate_probability(positive_cosines, bands, rows)))


def theoretical_candidate_rate(all_cosines, bands: int, rows: int) -> float:
    """``C_hat``: mean candidate probability over all-pair cosines."""
    return float(np.mean(band_candidate_probability(all_cosines, bands, rows)))


def grid_search(
    positive_cosines,
    all_cosines,
    min_recall: float = 0.95,
    bands_grid=HANDBOOK_BANDS_GRID,
    rows_grid=HANDBOOK_ROWS_GRID,
) -> list[dict]:
    """Score the handbook ``(b, r)`` grid and rank it by candidate rate.

    Returns one dictionary per configuration with the predicted recall, the
    predicted candidate rate and a ``feasible`` flag (recall >= ``min_recall``),
    sorted so that the recommended configuration is first: feasible rows come
    before infeasible ones, then increasing candidate rate, then smaller
    signatures. Pick the first entry to follow handbook 6.2 step 3.
    """
    if not 0.0 < min_recall <= 1.0:
        raise ValueError("min_recall must be in (0, 1]")
    rows: list[dict] = []
    for bands in bands_grid:
        for band_rows in rows_grid:
            recall = theoretical_recall(positive_cosines, bands, band_rows)
            rate = theoretical_candidate_rate(all_cosines, bands, band_rows)
            rows.append(
                {
                    "bands": int(bands),
                    "rows": int(band_rows),
                    "signature_bits": int(bands) * int(band_rows),
                    "recall": recall,
                    "candidate_rate": rate,
                    "threshold": approximate_threshold(bands, band_rows),
                    "feasible": bool(recall >= min_recall),
                }
            )
    rows.sort(key=lambda row: (not row["feasible"], row["candidate_rate"], row["signature_bits"]))
    return rows
