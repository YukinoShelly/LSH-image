"""E3's plumbing: the grid parser and the joins against E2 / A-3 deliverables.

The E3 sweep itself needs a cluster, but everything between the Spark run and the
CSV is pure Python and was previously untested -- which is exactly how the script
shipped with ``csv`` missing from its imports and failed two minutes into a run,
after the oracle had already been computed.  These tests import the module and
exercise the joins against the committed ``results/`` files.
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.spark_metrics import UNIFIED_FIELDS
from experiments import e03_end_to_end as e03

RESULTS = ROOT / "results"


class ParseGridTest(unittest.TestCase):
    def test_parses_b_r_m_triples(self):
        self.assertEqual(e03.parse_grid("128:10:0,64:8:2"), [(128, 10, 0), (64, 8, 2)])

    def test_ignores_blank_items(self):
        self.assertEqual(e03.parse_grid(" 128:10:0 , "), [(128, 10, 0)])

    def test_rejects_a_two_part_item(self):
        with self.assertRaises(SystemExit):
            e03.parse_grid("128:10")

    def test_rejects_an_empty_grid(self):
        with self.assertRaises(SystemExit):
            e03.parse_grid(" , ")


class ContractTest(unittest.TestCase):
    def test_header_is_the_16_5_contract(self):
        self.assertEqual(e03.E3_FIELDS, UNIFIED_FIELDS)


class JoinsTest(unittest.TestCase):
    def test_reads_the_committed_e2_sweep(self):
        measured = e03.load_e02_measured(RESULTS, "S")
        self.assertGreaterEqual(len(measured), 16, "E2 实测表应按 (b, r, m) 展开")
        self.assertIn((128, 10, 0), measured)
        entry = measured[(128, 10, 0)]
        self.assertGreater(entry["recall"], 0.9)
        self.assertLess(entry["cand_rate"], 0.2)

    def test_reads_the_committed_theoretical_grid(self):
        theory = e03.load_params_grid(RESULTS, "S")
        self.assertIn((128, 10), theory)
        self.assertAlmostEqual(theory[(128, 10)]["pred_cand_rate"], 0.1257, places=4)

    def test_missing_file_is_an_empty_mapping_not_a_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(e03.load_e02_measured(Path(tmp), "S"), {})
            self.assertEqual(e03.load_params_grid(Path(tmp), "Z"), {})

    def test_tier_selects_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "e02_measured_m.csv").write_text(
                "b,r,m,k_sig,queries,positives,mean_candidates,cand_rate,recall\n"
                "8,4,0,32,1,1,10,0.5,0.25\n", encoding="utf-8")
            self.assertEqual(e03.load_e02_measured(Path(tmp), "M"), {
                (8, 4, 0): {"recall": 0.25, "cand_rate": 0.5},
            })
            self.assertEqual(e03.load_e02_measured(Path(tmp), "S"), {})


if __name__ == "__main__":
    unittest.main()
