"""E14's pure parts: the timing summary, the upsert and the metric alignment.

The Spark side of E14 needs a cluster; what is new and worth pinning here is the
bookkeeping: how a batch of wall-clock samples becomes one row, how a partial
rerun merges into the existing CSV, and that the row layout matches the
committed ``results/e14_baselines_s.csv``.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e14_baselines import (
    FIELDS,
    positives_rows,
    score_rankings,
    summarise,
    to_row_indices,
)


class SummariseTest(unittest.TestCase):
    def test_median_and_throughput(self):
        row = summarise([1.0, 3.0, 2.0], queries=500)
        self.assertEqual(row["median_s"], 2.0)
        self.assertEqual(row["min_s"], 1.0)
        self.assertEqual(row["max_s"], 3.0)
        self.assertEqual(row["qps"], 250.0)

    def test_single_sample(self):
        row = summarise([1.5], queries=500)
        self.assertEqual(row["median_s"], 1.5)
        self.assertEqual(row["qps"], round(500 / 1.5, 2))

    def test_empty_samples_are_rejected(self):
        with self.assertRaises(ValueError):
            summarise([], queries=500)


class RankingMetricsTest(unittest.TestCase):
    def test_matches_hand_computed_ap(self):
        ranking = list(range(100))
        scored = score_rankings([ranking], [np.array([0])], [ranking])
        self.assertAlmostEqual(scored["map_at_100"], 1.0, places=6)
        self.assertAlmostEqual(scored["recall_at_100"], 1.0, places=6)

    def test_average_precision_uses_hit_ranks(self):
        # Hits at rank 1 and rank 3: AP = (1/1 + 2/3) / 2
        rankings = [[7, 100, 8] + list(range(9, 106))]
        labels = [np.array([7, 8])]
        scored = score_rankings(rankings, labels, [[7, 8]])
        self.assertAlmostEqual(scored["map_at_100"], (1 + 2 / 3) / 2, places=6)

    def test_positives_rows_is_aligned_with_queries(self):
        matrix = np.zeros((2, 5), dtype=bool)
        matrix[0, [1, 3]] = True
        matrix[1, 4] = True
        rows = positives_rows(matrix)
        self.assertEqual([list(row) for row in rows], [[1, 3], [4]])

    def test_recall_counts_the_oracle_share(self):
        # 半数的暴力 Top-100 出现在排序里 -> Recall@100 = 0.5
        oracle_row = list(range(100))
        ranking = list(range(50)) + list(range(200, 250))
        scored = score_rankings([ranking], [np.array([0])], [oracle_row])
        self.assertAlmostEqual(scored["recall_at_100"], 0.5)

    def test_row_indices_round_trip(self):
        ids = np.array([10000000, 20000000, 20000001])
        rankings = [[int(ids[2]), int(ids[0])]]
        self.assertEqual(to_row_indices(rankings, ids), [[2, 0]])


class RowLayoutTest(unittest.TestCase):
    def test_field_order_is_the_committed_header(self):
        self.assertEqual(
            FIELDS,
            ["exp", "tier", "method", "engine", "queries", "library", "partitions",
             "repeats", "median_s", "min_s", "max_s", "qps", "cand_rate",
             "map_at_100", "recall_at_100", "shuffle_read_bytes",
             "shuffle_write_bytes", "notes"],
        )

    def test_committed_csv_uses_that_header(self):
        import csv

        with (ROOT / "results" / "e14_baselines_s.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, FIELDS)
            rows = list(reader)
        self.assertTrue(rows)
        methods = {(row["method"], row["engine"]) for row in rows}
        self.assertIn(("brute", "single"), methods)
        self.assertIn(("angular", "spark"), methods)


class MergeRowsTest(unittest.TestCase):
    def test_partial_rerun_keeps_other_rows(self):
        from experiments.e14_baselines import merge_rows

        base = {"exp": "e14", "tier": "S", "queries": 500, "library": 32098,
                "partitions": 1, "repeats": 3, "median_s": 1.0, "min_s": 1.0,
                "max_s": 1.0, "qps": 500.0, "cand_rate": 1.0, "map_at_100": 0.9,
                "recall_at_100": 1.0, "shuffle_read_bytes": None,
                "shuffle_write_bytes": None}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e14_baselines_s.csv"
            merge_rows(path, [dict(base, method="brute", engine="single", notes="a")])
            merge_rows(path, [dict(base, method="angular", engine="single", notes="b")])
            text = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(text), 3)                       # header + two rows
        self.assertIn("brute", text[1])
        self.assertIn("angular", text[2])

    def test_same_key_is_replaced(self):
        from experiments.e14_baselines import merge_rows

        base = {"exp": "e14", "tier": "S", "method": "brute", "engine": "spark",
                "queries": 500, "library": 32098, "partitions": 8, "repeats": 3,
                "median_s": 1.0, "min_s": 1.0, "max_s": 1.0, "qps": 500.0,
                "cand_rate": 1.0, "map_at_100": 0.9, "recall_at_100": 1.0,
                "shuffle_read_bytes": None, "shuffle_write_bytes": None,
                "notes": "n"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e14_baselines_s.csv"
            merge_rows(path, [base])
            merge_rows(path, [dict(base, median_s=2.0, qps=250.0)])
            text = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(text), 2)


if __name__ == "__main__":
    unittest.main()
