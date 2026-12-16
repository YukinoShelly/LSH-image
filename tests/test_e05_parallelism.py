"""E5's arithmetic: the median summary and the two derived columns.

The handbook fixes both the grid and the efficiency formula:

    partitions {4, 8, 16, 32} x workers {1, 2}
    speedup    S_p = T_1 / T_p
    efficiency E_p = T_1 / (p * T_p)

so the grid and the formula are pinned here rather than left to drift.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e05_parallelism import (
    DEFAULT_PARTITIONS,
    DEFAULT_WORKERS,
    E05_FIELDS,
    annotate_speedup,
    summarise,
)


def row(partitions, workers, median_s, algo="simhash", tier="S"):
    return {"exp": "e05", "algo": algo, "tier": tier, "partitions": partitions,
            "workers": workers, "median_s": median_s, "speedup": "", "efficiency": ""}


class GridTest(unittest.TestCase):
    def test_the_grid_is_the_handbook_s(self):
        self.assertEqual(DEFAULT_PARTITIONS, (4, 8, 16, 32))
        self.assertEqual(DEFAULT_WORKERS, (1, 2))

    def test_required_columns_are_present(self):
        for column in ("partitions", "workers", "executors", "median_s",
                       "speedup", "efficiency", "tasks"):
            self.assertIn(column, E05_FIELDS)


class SummariseTest(unittest.TestCase):
    def test_median_and_range(self):
        result = summarise([3.0, 1.0, 2.0])
        self.assertEqual(result["repeats"], 3)
        self.assertEqual(result["median_s"], 2.0)
        self.assertEqual(result["min_s"], 1.0)
        self.assertEqual(result["max_s"], 3.0)

    def test_median_of_an_even_count_averages_the_middle_pair(self):
        self.assertEqual(summarise([1.0, 2.0, 4.0, 8.0])["median_s"], 3.0)

    def test_a_single_sample_is_its_own_median(self):
        result = summarise([4.82])
        self.assertEqual(result, {"repeats": 1, "median_s": 4.82,
                                  "min_s": 4.82, "max_s": 4.82})

    def test_the_order_of_the_samples_does_not_matter(self):
        self.assertEqual(summarise([5, 1, 3]), summarise([1, 3, 5]))


class SpeedupTest(unittest.TestCase):
    def test_one_worker_is_its_own_baseline(self):
        rows = [row(4, 1, 10.0)]
        annotate_speedup(rows)
        self.assertEqual(rows[0]["speedup"], 1.0)
        self.assertEqual(rows[0]["efficiency"], 1.0)

    def test_two_workers_halve_the_time_gives_efficiency_one(self):
        rows = [row(16, 1, 10.0), row(16, 2, 5.0)]
        annotate_speedup(rows)
        self.assertEqual(rows[1]["speedup"], 2.0)
        self.assertEqual(rows[1]["efficiency"], 1.0)

    def test_efficiency_divides_by_the_worker_count(self):
        rows = [row(16, 1, 10.0), row(16, 2, 7.5)]
        annotate_speedup(rows)
        self.assertEqual(rows[1]["speedup"], 1.333)
        self.assertEqual(rows[1]["efficiency"], 0.667)

    def test_each_partition_count_has_its_own_baseline(self):
        rows = [row(4, 1, 10.0), row(32, 1, 4.0), row(4, 2, 9.0), row(32, 2, 2.0)]
        annotate_speedup(rows)
        speedups = {(r["partitions"], r["workers"]): r["speedup"] for r in rows}
        self.assertEqual(speedups[(4, 2)], 1.111)
        self.assertEqual(speedups[(32, 2)], 2.0)

    def test_families_do_not_share_a_baseline(self):
        rows = [row(8, 1, 10.0, algo="simhash"), row(8, 1, 20.0, algo="minhash"),
                row(8, 2, 5.0, algo="simhash")]
        annotate_speedup(rows)
        self.assertEqual(rows[2]["speedup"], 2.0, "simhash 用自己的 10 s 基线")

    def test_a_row_without_a_baseline_stays_blank(self):
        rows = [row(8, 2, 5.0)]
        annotate_speedup(rows)
        self.assertEqual(rows[0]["speedup"], "")
        self.assertEqual(rows[0]["efficiency"], "")

    def test_a_zero_time_cannot_be_divided(self):
        rows = [row(8, 1, 5.0), row(8, 2, 0.0)]
        annotate_speedup(rows)
        self.assertEqual(rows[1]["speedup"], 0.0)


if __name__ == "__main__":
    unittest.main()
