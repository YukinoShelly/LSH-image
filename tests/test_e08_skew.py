"""E8's plumbing: the policy grid, the long-tail rows and the recall backfill.

No cluster is needed.  ``backfill_recall`` is the part that actually broke things
in practice: the MinHash ``none`` baseline is a separate, hours-long process from
the governed sweep, so the recall column has to be stitched in from the CSV
afterwards rather than computed inside one run.
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e08_skew import (
    E8_FIELDS,
    MERGE_KEY,
    TAIL_FIELDS,
    backfill_recall,
    policy_grid,
    tail_rows,
)
from eval.spark_metrics import write_unified_csv
from pipeline.near_dup import SkewPolicy


class PolicyGridTest(unittest.TestCase):
    def test_none_comes_first_and_labels_itself(self):
        grid = policy_grid([200, 500], ["truncate"])
        self.assertEqual([policy.tag for policy in grid],
                         ["none", "truncate200", "truncate500"])
        self.assertEqual(grid[0].mode, "none")

    def test_every_mode_is_expanded_over_every_cap(self):
        grid = policy_grid([50, 100], ["truncate", "split"])
        self.assertEqual(len(grid), 5)
        self.assertEqual({policy.mode for policy in grid}, {"none", "truncate", "split"})

    def test_none_can_be_left_out(self):
        grid = policy_grid([50], ["truncate"], include_none=False)
        self.assertEqual([policy.mode for policy in grid], ["truncate"])

    def test_split_carries_the_sub_bits(self):
        policy = policy_grid([200], ["split"])[1]
        self.assertEqual((policy.mode, policy.cap, policy.sub_bits), ("split", 200, 4))

    def test_grid_is_all_skew_policies(self):
        for policy in policy_grid([200], ["truncate", "split"]):
            self.assertIsInstance(policy, SkewPolicy)


class TailRowsTest(unittest.TestCase):
    def test_cumulative_percentages_run_from_the_large_end(self):
        histogram = [(1, 3), (2, 1), (4, 1)]     # sizes ascending: 5 buckets
        rows = tail_rows("mih", "S", histogram)
        self.assertEqual([row["size"] for row in rows], [4, 2, 1])
        # pairs: C(4,2)=6 (x1) + C(2,2)=1 (x1) + C(1,2)=0 (x3) = 7
        self.assertEqual(rows[0]["pairs"], 6)
        self.assertEqual(rows[0]["bucket_pct"], round(100 * 1 / 5, 4))
        self.assertEqual(rows[0]["pair_pct"], round(100 * 6 / 7, 4))
        self.assertEqual(rows[1]["pair_pct"], 100.0, "前两行已经覆盖全部非零对")
        self.assertEqual(rows[-1]["pair_pct"], 100.0, "0 对的桶不改变累计")

    def test_a_single_bucket_is_100_percent(self):
        rows = tail_rows("simhash", "S", [(3, 1)])
        self.assertEqual(rows[0]["pair_pct"], 100.0)
        self.assertEqual(rows[0]["bucket_pct"], 100.0)

    def test_columns_match_the_figure_contract(self):
        rows = tail_rows("mih", "S", [(2, 1)])
        self.assertEqual(sorted(rows[0]), sorted(TAIL_FIELDS))


class BackfillRecallTest(unittest.TestCase):
    @staticmethod
    def row(algo, mode, cap, edges, recall=""):
        entry = {field: "" for field in E8_FIELDS}
        entry.update({"exp": "e08", "algo": algo, "tier": "S", "mode": mode,
                      "cap": cap, "sub_bits": 4 if mode == "split" else "",
                      "edges": edges, "recall_vs_none": recall})
        return entry

    def test_fills_governed_rows_from_the_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e08_skew_s.csv"
            write_unified_csv(path, [
                self.row("minhash", "none", "", 4000),
                self.row("minhash", "truncate", 200, 2000),
                self.row("minhash", "split", 200, 3600),
            ], key=MERGE_KEY, fieldnames=E8_FIELDS)
            changed = backfill_recall(path)
            rows = {(r["mode"], r["cap"]): r for r in
                    csv.DictReader(path.open(encoding="utf-8", newline=""))}
        self.assertEqual(changed, 3)
        self.assertEqual(rows[("none", "")]["recall_vs_none"], "1.000000")
        self.assertEqual(rows[("truncate", "200")]["recall_vs_none"], "0.500000")
        self.assertEqual(rows[("split", "200")]["recall_vs_none"], "0.900000")

    def test_leaves_rows_without_a_baseline_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e08_skew_s.csv"
            write_unified_csv(path, [
                self.row("minhash", "truncate", 200, 2000),
            ], key=MERGE_KEY, fieldnames=E8_FIELDS)
            backfill_recall(path)
            row = next(iter(csv.DictReader(path.open(encoding="utf-8", newline=""))))
        self.assertEqual(row["recall_vs_none"], "")

    def test_baselines_do_not_leak_between_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e08_skew_s.csv"
            write_unified_csv(path, [
                self.row("mih", "none", "", 1000),
                self.row("minhash", "truncate", 200, 500),
            ], key=MERGE_KEY, fieldnames=E8_FIELDS)
            backfill_recall(path)
            row = next(r for r in csv.DictReader(path.open(encoding="utf-8", newline=""))
                       if r["algo"] == "minhash")
        self.assertEqual(row["recall_vs_none"], "")

    def test_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e08_skew_s.csv"
            write_unified_csv(path, [
                self.row("mih", "none", "", 1454),
                self.row("mih", "truncate", 200, 820),
            ], key=MERGE_KEY, fieldnames=E8_FIELDS)
            self.assertEqual(backfill_recall(path), 2)
            self.assertEqual(backfill_recall(path), 0, "第二次不该再改动")

    def test_missing_file_is_not_an_error(self):
        self.assertEqual(backfill_recall(Path("/nonexistent/e08.csv")), 0)


if __name__ == "__main__":
    unittest.main()
