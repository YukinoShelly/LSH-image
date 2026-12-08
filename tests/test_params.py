"""The closed-form predictions must reproduce the handbook's own parameter table.

Handbook section 6.2 publishes candidate rates for six ``(b, r)`` pairs. Recomputing
them from ``1 - (1 - p**r)**b`` is a cheap proof that the banding model -- and the
``(b, r)`` search that rests on it -- is implemented the way the handbook means it.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lsh.params import (
    HANDBOOK_BANDS_GRID,
    HANDBOOK_ROWS_GRID,
    approximate_threshold,
    band_candidate_probability,
    grid_search,
    simhash_bit_collision,
    theoretical_candidate_rate,
    theoretical_recall,
)

# Handbook 6.2, "参数的理论表". The "random" column is the cosine-0 row.
HANDBOOK_TABLE = {
    (16, 8): {"random": 0.061, 0.5: 0.471, 0.6: 0.634, 0.7: 0.804, 0.8: 0.938},
    (32, 8): {"random": 0.118, 0.5: 0.720, 0.6: 0.866, 0.7: 0.961, 0.8: 0.996},
    (32, 10): {"random": 0.031, 0.5: 0.429, 0.6: 0.626, 0.7: 0.831, 0.8: 0.967},
    (64, 10): {"random": 0.061, 0.5: 0.674, 0.6: 0.860, 0.7: 0.971, 0.8: 0.999},
    (64, 12): {"random": 0.016, 0.5: 0.391, 0.6: 0.621, 0.7: 0.859, 0.8: 0.985},
    (128, 12): {"random": 0.031, 0.5: 0.629, 0.6: 0.856, 0.7: 0.980, 0.8: 1.000},
}

TABLE_TOLERANCE = 0.002


class HandbookTableTests(unittest.TestCase):
    def test_reproduces_handbook_parameter_table(self):
        for (bands, rows), expected in HANDBOOK_TABLE.items():
            for cosine, wanted in expected.items():
                value = float(band_candidate_probability(0.0 if cosine == "random" else cosine,
                                                         bands, rows))
                self.assertAlmostEqual(
                    value, wanted, delta=TABLE_TOLERANCE,
                    msg=f"(b={bands}, r={rows}) cos={cosine}: computed {value:.4f}, "
                        f"handbook {wanted:.3f}",
                )

    def test_bit_collision_endpoints(self):
        self.assertAlmostEqual(float(simhash_bit_collision(1.0)), 1.0, places=12)
        self.assertAlmostEqual(float(simhash_bit_collision(-1.0)), 0.0, places=12)
        self.assertAlmostEqual(float(simhash_bit_collision(0.0)), 0.5, places=12)

    def test_approximate_threshold(self):
        self.assertAlmostEqual(approximate_threshold(16, 8), 16 ** -0.125, places=12)
        self.assertAlmostEqual(approximate_threshold(32, 10), 32 ** -0.1, places=12)
        self.assertGreater(approximate_threshold(16, 8), approximate_threshold(32, 8))

    def test_candidate_rate_grows_with_cosine(self):
        rates = [float(band_candidate_probability(cosine, 32, 8))
                 for cosine in (0.0, 0.3, 0.5, 0.7, 0.9)]
        self.assertEqual(rates, sorted(rates))

    def test_recall_grows_with_bands(self):
        cosines = np.full(200, 0.72)
        recalls = [theoretical_recall(cosines, bands, 8)
                   for bands in (16, 32, 64, 128)]
        self.assertEqual(recalls, sorted(recalls))


class GridSearchTests(unittest.TestCase):
    def setUp(self):
        self.positive = np.full(500, 0.85)
        self.everything = np.concatenate([np.zeros(4_000), np.full(500, 0.85)])

    def test_ranks_feasible_configurations_by_candidate_rate(self):
        rows = grid_search(self.positive, self.everything, min_recall=0.95)
        self.assertEqual(len(rows), len(HANDBOOK_BANDS_GRID) * len(HANDBOOK_ROWS_GRID))
        self.assertTrue(all(row["signature_bits"] == row["bands"] * row["rows"] for row in rows))

        best = rows[0]
        self.assertTrue(best["feasible"], "the recommended configuration must clear the gate")
        self.assertGreaterEqual(best["recall"], 0.95)

        feasible_rates = [row["candidate_rate"] for row in rows if row["feasible"]]
        self.assertAlmostEqual(best["candidate_rate"], min(feasible_rates), places=12)

        flags = [row["feasible"] for row in rows]
        self.assertEqual(flags, sorted(flags, reverse=True), "feasible rows come first")

    def test_rejects_bad_recall_target(self):
        for target in (0.0, 1.5, -0.1):
            with self.assertRaises(ValueError):
                grid_search(self.positive, self.everything, min_recall=target)

    def test_candidate_rate_uses_all_pairs(self):
        rows = grid_search(self.positive, self.everything, min_recall=0.95)
        for row in rows:
            expected = theoretical_candidate_rate(self.everything, row["bands"], row["rows"])
            self.assertAlmostEqual(row["candidate_rate"], expected, places=12)


if __name__ == "__main__":
    unittest.main()
