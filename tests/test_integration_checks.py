"""Integration acceptance. These tests use labelled positives and explicit negatives."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from common.config import load_config
from demo.app import build_app
from demo.providers.interfaces import SearchOutcome
from experiments.e02_probe_grid import measure
from experiments.e03_binary_filter import binary_codes, shortlist
from experiments.e06_minhash_vs_simhash import signatures, minhash_mask
from experiments.retrieval_reference import exact, simhash_masks, top
from lsh.minhash import MinHash
from tests.verify_live import confusion


class SignedCases(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1.,0],[1.,0],[-1.,0],[0.,1]])
        self.q = np.array([0])
        self.ids = np.array([40, 20, 10, 30])
        self.pos = np.array([[False,True,False,False]])

    def test_simhash_identical_opposite_and_self_exclusion(self):
        masks = list(simhash_masks(self.x,self.q,4,4,71,2))
        self.assertEqual(len(masks),3)
        for row in masks:
            self.assertTrue(row[0,1])
            self.assertFalse(row[0,0] or row[0,2])
        for a,b in zip(masks,masks[1:]):
            self.assertTrue(np.all(~a | b))

    def test_grid_uses_ground_truth_and_detects_dominated_points(self):
        rows = measure(self.x,self.q,self.pos,load_config(),[(4,4)])
        self.assertEqual([r["recall"] for r in rows],[1,1,1])
        self.assertEqual(rows[0]["pareto"],1)
        for r in rows:
            self.assertEqual(r["pareto"],int(r["cand_rate"] == rows[0]["cand_rate"]))

    def test_batched_minhash_matches_scalar_with_negative_components(self):
        x = np.random.default_rng(91).normal(size=(18,7))
        model = MinHash(32,seed=2)
        fast = signatures(np.stack([model.counts(row) for row in x]),model)
        np.testing.assert_array_equal(fast,np.stack([model.signature(v) for v in x]))

    def test_minhash_needs_a_complete_band_and_rejects_empty_counts(self):
        sig = np.array([[1,2,3,4],[1,2,7,8],[1,9,3,8],[5,6,3,4]])
        np.testing.assert_array_equal(minhash_mask(sig,self.q,2),[[False,True,False,True]])
        with self.assertRaises(ValueError):
            minhash_mask(sig,self.q,3)
        with self.assertRaises(ValueError):
            signatures(np.zeros((1,6),dtype=int), MinHash())

    def test_independent_jaccard_matches_multiset_reference(self):
        x = np.vstack([self.x,[.6,-.8]])
        c,cos,jac = exact(x,self.q)
        self.assertEqual(c.shape,(5,4))
        np.testing.assert_allclose(jac[0], [MinHash().jaccard(x[0],v) for v in x])
        np.testing.assert_array_equal(cos[0,:3],[1,1,-1])

    def test_exact_ranking_never_keeps_self_and_breaks_ties_by_id(self):
        np.testing.assert_array_equal(top(np.ones((1,4)),self.ids,self.q,3),[[2,1,3]])
        with self.assertRaises(ValueError):
            top(np.ones((1,4)),self.ids,self.q,4)

    def test_hamming_filter_cannot_admit_non_candidates(self):
        bits = binary_codes(self.x,64,7)
        np.testing.assert_array_equal(shortlist(bits,self.ids,0,np.ones(4,bool),1),[1])
        np.testing.assert_array_equal(shortlist(bits,self.ids,0,np.array([1,0,1,0]),2),[2])
        with self.assertRaises(ValueError):
            binary_codes(self.x,5,7)
        with self.assertRaises(ValueError):
            shortlist(bits,self.ids,0,np.ones(4,bool),0)

    def test_bad_recall_does_not_leak_into_json(self):
        for value in [True, -0.01, 1.01, float("nan"),float("inf")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                SearchOutcome("ready","lsh",recall_at_100=value)
        self.assertEqual(SearchOutcome("ready","lsh",recall_at_100=0).to_dict("id")["recall_at_100"],0)

    def test_mutually_incompatible_index_options_are_rejected(self):
        with self.assertRaises(SystemExit):
            build_app("fixture",measure_recall=True)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("index.sqlite3","buckets.sqlite"):
                (root/name).touch()
            with self.assertRaisesRegex(SystemExit,"两种索引"):
                build_app("lsh",root)

    def test_all_confusion_matrix_cells_and_label_tampering(self):
        gt = {"a":{"x":"strong"},"b":{"y":"strong"}}
        def pair(a,b,ok):
            return dict(left=dict(image_id=a),right=dict(image_id=b),variant_type="strong",verified=ok)
        correct,wrong = pair("a","x",True),pair("a","y",False)
        result = confusion([correct,wrong],gt,set(gt))
        self.assertEqual(result["strong"],dict(tp=1,fp=1,tn=1,fn=1))
        for corrupt in [[correct,correct],[pair("a","y",True)],[pair("d","x",False)]]:
            with self.assertRaises(ValueError):
                confusion(corrupt,gt,set(gt))


class ArtifactChecks(unittest.TestCase):
    def records(self,name):
        with (Path(__file__).resolve().parents[1]/"results"/name).open() as f:
            return list(csv.DictReader(f))

    def test_tier_coverage_and_recall_denominators(self):
        rows = self.records("metrics_e03.csv")
        self.assertEqual({r["tier"] for r in rows},{"S","M"})
        self.assertEqual(len({(r["tier"],r["b"],r["r"],r["m"]) for r in rows}),len(rows))
        for tier in ("s","m"):
            grid = self.records(f"e02_probe_grid_{tier}.csv")
            self.assertEqual(len({(r["b"],r["r"],r["m"]) for r in grid}),48)
            for row in grid:
                self.assertEqual((row["queries"],row["positives"]),("500","991"))
            for row in rows:
                if row["tier"].lower() != tier:
                    continue
                same = next(g for g in grid if all(g[k]==row[k] for k in ("b","r","m")))
                self.assertAlmostEqual(float(row["cand_rate"]),float(same["cand_rate"]),delta=.0001)
                if row["m"] != "0":
                    self.assertEqual((row["pred_recall"],row["pred_cand_rate"]),("",""))

    def test_baselines_and_hamming_budget(self):
        for row in self.records("e03_binary_filter.csv"):
            self.assertLessEqual(float(row["rerank_rate"]),.05)
            self.assertGreater(float(row["raw_cand_rate"]),float(row["rerank_rate"]))
            self.assertGreaterEqual(float(row["raw_recall_at_100"]),float(row["recall_at_100"]))
        for row in self.records("e13_mllib_mini.csv"):
            self.assertGreater(int(row["compared"]),0)
            self.assertLess(float(row["max_distance_error"]),1e-5)


if __name__ == "__main__":
    unittest.main()
