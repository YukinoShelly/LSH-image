"""Optimized and reference paths must agree on what is measured."""
import csv
from pathlib import Path
import unittest

import numpy as np

from demo.app import create_app
from demo.providers.interfaces import SearchOutcome, SignatureScan
from experiments.e07_geometry import choose, evaluate
from features.geometry import spatial_support
from lsh.angular import AngularIndex
from pipeline.angular_batch import partition_top
from pipeline.query_batch import merge_top


class SignatureTests(unittest.TestCase):
    def test_radius_is_inclusive_and_never_a_hard_topk(self):
        x = np.ones((4, 20))
        x[1, :9] = -1
        x[2, :10] = -1
        x[3] = -1
        index = AngularIndex(x, np.eye(20))
        self.assertEqual(index.radius, 9)
        np.testing.assert_array_equal(index.positions(x[0]), [0, 1])
        self.assertFalse(index.codes.flags.writeable)

    def test_matches_unpacked_signs_across_blocks(self):
        rng = np.random.default_rng(55)
        x = rng.normal(size=(1030, 32))
        for width in (1, 9, 64, 70, 1280):
            w = rng.normal(size=(32, width))
            signs = x @ w >= 0
            expected = np.flatnonzero((signs != signs[-1]).sum(1) * 100 <= 45 * width)
            np.testing.assert_array_equal(AngularIndex(x, w).positions(x[-1]), expected)

    def test_empty_and_invalid_signatures(self):
        index = AngularIndex(np.empty((0, 2)), np.eye(2))
        self.assertEqual(len(index.positions([1., 0.])), 0)
        for q in ([np.nan, 0.], [1.], [[1., 2.]]):
            with self.assertRaises(ValueError):
                index.positions(q)
        with self.assertRaises(ValueError):
            AngularIndex(np.ones((1, 2)), np.zeros((2, 0)))

    def test_absent_provider_and_bad_metadata(self):
        res = create_app().test_client().post("/api/search", data={"image_id":"query-hit", "mode":"angular"},
                                               content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json()["error"]["code"], "invalid_mode")
        with self.assertRaises(ValueError):
            SignatureScan(5, 20, 21)
        with self.assertRaises(ValueError):
            SearchOutcome("ready", "lsh", candidate_count=6, signature_scan=SignatureScan(5, 20, 9))

    def test_disjoint_spark_blocks_merge_counts_and_ties(self):
        v = np.array([1., 1.]) / np.sqrt(2)
        rows = [(9, v), (7, v), (8, -v), (1, v)]
        parts = list(partition_top(rows, [(9, v)], np.eye(2), 1, block=2))
        (count, best) = merge_top(parts[0][1], parts[1][1], 1, ascending=False)
        self.assertEqual((count, best[0][0]), (2, 1))
        self.assertAlmostEqual(best[0][1], 1.)
        with self.assertRaises(ValueError):
            list(partition_top([(1, np.zeros(2))], [(2,v)], np.eye(2), 1))


class GeometryTests(unittest.TestCase):
    def test_rotation_supported_but_scramble_and_repetition_rejected(self):
        x = np.eye(256, dtype=np.float32)
        turn = np.rot90(np.arange(256).reshape(16,16)).ravel()
        self.assertEqual(spatial_support(x, x[turn]), 256)
        self.assertLess(spatial_support(x, x[np.random.default_rng(32).permutation(256)]), 24)
        self.assertEqual(spatial_support(x, np.tile(x[0], (256,1))), 0)
        with self.assertRaises(ValueError):
            spatial_support(x, x[:-1])

    def test_ambiguity_and_missing_control(self):
        self.assertIsNone(choose([]))
        self.assertIsNone(choose([(1,23)]))
        self.assertIsNone(choose([(1,43), (2,43)]))
        self.assertEqual(choose([(5,16), (7,28)]), (7,28,16))
        self.assertIsNone(choose([(i, 5) for i in range(4)]+[(7,90)]))
        # Removing the true winner can expose a plausible impostor.
        from unittest.mock import patch
        with patch("experiments.e07_geometry.spatial_support", side_effect=[80, 30, 0, 0, 0]):
            matches, rows = evaluate([0], [1, 2, 3, 4, 5], {0: 1}, {0: {"attack": "strong"}},
                                     dict.fromkeys(range(6)), [[0,1,2,3,4]], np.array([[1,0,0,0,0]], bool))
        self.assertEqual(matches[0], (0, 80, 30))
        geom = next(r for r in rows if r["method"] == "geometry" and r["split"] == "all")
        self.assertEqual((geom["tp"], geom["fp"], geom["absent_false_accepts"]), (1,0,1))


class MeasurementTests(unittest.TestCase):
    def records(self, name):
        with (Path(__file__).resolve().parents[1]/"results"/name).open() as f:
            return list(csv.DictReader(f))

    def test_counters_and_spark_parity(self):
        records = self.records("e03_angular.csv")
        for tier in "SM":
            rows = [r for r in records if r["tier"] == tier]
            self.assertEqual(len({r["seed"] for r in rows}), 5)
            for row in rows:
                self.assertEqual(row["library"], row["signatures_scanned"])
                self.assertAlmostEqual(float(row["cand_rate"]), float(row["mean_candidates"])/int(row["library"]), 6)
                self.assertGreaterEqual(float(row["recall_at_100"]), .95)
                self.assertLessEqual(float(row["map_loss"]), .01)
                self.assertLessEqual(float(row["cand_rate"]), .05)
        for r in self.records("e03_angular_spark.csv"):
            ref = next(item for item in records if item["tier"] == r["tier"] and item["seed"] == r["seed"])
            for key in ("cand_rate", "recall_at_100", "map_at_100"):
                self.assertAlmostEqual(float(ref[key]), float(r[key]), 5)
            self.assertEqual(r["queries"], r["matched_top100"])
            self.assertLess(float(r["max_score_error"]), 1e-4)

    def test_geometry_negative_totals_and_split(self):
        rows = self.records("e07_geometry.csv")
        self.assertEqual(len(rows),18)
        for r in rows:
            self.assertEqual(int(r["queries"]), int(r["tp"])+int(r["fn"]))
            self.assertEqual(int(r["queries"]), int(r["absent_rejects"])+int(r["absent_false_accepts"]))
            self.assertEqual(int(r["queries"])*(int(r["gallery"])-1), int(r["tn"])+int(r["fp"]))
            if r["split"] == "all":
                subs = [s for s in rows if s["method"] == r["method"] and s["attack"] == r["attack"]
                        and s["split"] != "all"]
                for key in ("tp", "fp", "fn", "tn", "absent_false_accepts"):
                    self.assertEqual(int(r[key]), sum(int(s[key]) for s in subs))

    def test_live_evidence_includes_byte_identical_self_matches(self):
        rows = self.records("c05_angular_s.csv")
        self.assertEqual(len({r["qid"] for r in rows}), 500)
        self.assertTrue(any(int(r["excluded"]) > 1 for r in rows))
        for r in rows:
            self.assertEqual(r["same_ids"], "True")
            self.assertEqual(r["candidates"], r["expected"])
            self.assertEqual(r["recall"], r["expected_recall"])
            self.assertLess(float(r["delta"]), 1e-4)
