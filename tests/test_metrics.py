"""Metric definitions must match handbook section 8.2 exactly."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.metrics import average_precision, mean_average_precision, precision_at_k, recall_at_k


class AveragePrecisionTests(unittest.TestCase):
    def test_perfect_ranking_is_one(self):
        self.assertAlmostEqual(average_precision([1, 2, 3], {1, 2, 3}), 1.0)

    def test_missing_positive_contributes_zero(self):
        # hits at rank 1 and 2, third positive never returned
        self.assertAlmostEqual(average_precision([1, 2, 9, 10], {1, 2, 3}), (1 / 1 + 2 / 2) / 3)

    def test_no_hits_is_zero(self):
        self.assertEqual(average_precision([7, 8, 9], {1, 2}), 0.0)

    def test_hits_further_down_score_lower(self):
        first = average_precision([1, 9, 9, 2], {1, 2})
        second = average_precision([9, 9, 1, 2], {1, 2})
        self.assertGreater(first, second)

    def test_requires_a_positive(self):
        with self.assertRaises(ValueError):
            average_precision([1, 2], set())

    def test_mean_over_queries(self):
        rankings = [[1, 2], [3, 4]]
        positives = [{1, 2}, {4, 9}]
        expected = (1.0 + (1 / 2) / 2) / 2
        self.assertAlmostEqual(mean_average_precision(rankings, positives), expected)


class RecallAndPrecisionTests(unittest.TestCase):
    def test_recall_at_k_uses_k_as_denominator(self):
        # handbook 8.2: |LSH candidates ∩ ground truth| / k
        self.assertAlmostEqual(recall_at_k([1, 2, 9], {1, 2, 3}, 3), 2 / 3)
        self.assertAlmostEqual(recall_at_k([1, 2, 9], {1, 2, 3}, 2), 1.0)

    def test_recall_at_k_truncates_to_available_results(self):
        self.assertAlmostEqual(recall_at_k([1], {1}, 10), 0.1)

    def test_recall_at_k_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            recall_at_k([1], {1}, 0)

    def test_precision_at_k(self):
        self.assertAlmostEqual(precision_at_k([1, 9, 2], {1, 2}, 3), 2 / 3)
        self.assertAlmostEqual(precision_at_k([1, 9], {1, 2}, 3), 1 / 2)
        self.assertEqual(precision_at_k([], {1}, 3), 0.0)


if __name__ == "__main__":
    unittest.main()
