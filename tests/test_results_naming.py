"""The committed ``results/`` tree must follow docs/路径约定.md.

Handbook §8.9 names the unified experiment CSV ``results/metrics_<exp>.csv`` and
16.5 carries ``tier`` as a column, so the tier belongs in the filename nowhere
else and must not create a sub-directory.  These checks keep the layout from
drifting back to the ``results/<tier>/`` form that earlier runs produced.
"""

import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"

# Contract 16.5 -- pinned here on purpose: the point of a contract test is to
# fail when the implementation and the handbook disagree.
UNIFIED_FIELDS = [
    "exp", "tier", "algo", "feature", "b", "r", "m", "k_sig", "seed",
    "n_parts", "workers",
    "brute_map", "lsh_map", "map_loss", "recall_at_100", "cand_rate",
    "pred_recall", "pred_cand_rate",
    "stage_time_s", "shuffle_read_bytes", "shuffle_write_bytes", "notes",
]


class ResultsLayoutTest(unittest.TestCase):
    def test_results_has_no_subdirectories(self):
        """docs/路径约定.md §3: the tier is encoded in the filename only."""
        directories = [path.name for path in RESULTS.iterdir() if path.is_dir()]
        self.assertEqual(directories, [], f"results/ 下不应有子目录: {directories}")

    def test_only_report_artifacts_are_committed(self):
        """Big binaries stay in {results_root}; only CSV/JSON are committed."""
        suffixes = {path.suffix for path in RESULTS.iterdir()}
        self.assertTrue(suffixes <= {".csv", ".json", ".md"}, suffixes)

    def test_metrics_csv_uses_the_unified_header(self):
        path = RESULTS / "metrics_e01.csv"
        self.assertTrue(path.is_file(), "缺少 results/metrics_e01.csv")
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, UNIFIED_FIELDS)
            rows = list(reader)
        self.assertTrue(rows, "metrics_e01.csv 只有表头")
        for row in rows:
            self.assertIn(row["tier"], {"S", "M", "L"})

    def test_legacy_tier_named_metrics_file_is_gone(self):
        self.assertFalse((RESULTS / "e01_feature_s.csv").exists(),
                         "e01_feature_s.csv 已按契约改名为 metrics_e01.csv")

    def test_parameter_grid_keeps_its_own_header(self):
        """16.5 只在 §9 的统一指标 CSV 上适用；参数网格有自己的表头。"""
        path = RESULTS / "params_grid_s.csv"
        self.assertTrue(path.is_file())
        with path.open(encoding="utf-8", newline="") as handle:
            self.assertEqual(
                csv.DictReader(handle).fieldnames,
                ["b", "r", "k_sig", "R_hat", "C_hat", "threshold", "feasible"],
            )


if __name__ == "__main__":
    unittest.main()
