"""Small deterministic checks for E1, E7 and the read-only live views."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from data_prep.pack_parquet import copydays_records
from data_prep.prepare_copydays import add_controls
from demo.providers.read_views import DuplicateGallery, experiments
from experiments.e01_feature import query_scores, query_metrics
from experiments.e07_neardup import summarize, sweep


class FeatureTests(unittest.TestCase):
    def test_qe_excludes_query_twice(self):
        x = np.array([[1, 0], [.8, .6], [.6, .8], [0, 1]])
        scores = query_scores(x, [0], topn=1, alpha=1)
        expanded = x[0] + .8 * x[1]
        self.assertEqual(scores[0, 0], -np.inf)
        np.testing.assert_allclose(scores[0, 1:], (expanded @ x[1:].T) / np.linalg.norm(expanded))
        with self.assertRaises(ValueError):
            query_scores(x, [0], topn=4)

    def test_maximum_is_computed_per_gallery_image(self):
        matrix = np.eye(3)
        views = matrix[[0, 2, 0, 0]][None]
        scores = query_scores(matrix, [0], orientations=views)
        np.testing.assert_array_equal(scores, [[-np.inf, 0, 1]])
        self.assertEqual(query_metrics(scores, [0], np.array([12, 13, 14]), np.array([8, -1, 8])), (1., 1.))


class DuplicateTests(unittest.TestCase):
    def test_numbered_variants_and_local_controls(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ["original/200000.jpeg", "strong/200001.jpg", "jpeg/200000.jpeg"]:
                path = root / name
                path.parent.mkdir()
                Image.new("RGB", (120, 112)).save(path)
            rows, counts = copydays_records(root)
            self.assertEqual(counts["originals"], 1)
            self.assertEqual({r.group for r in rows}, {0})
            controls = list(add_controls(rows, root / "local"))
            self.assertEqual([r.attack for r in controls], ["control_crop"] * 3)
            Image.new("RGB", (40, 40)).save(root / "strong/200101.jpg")
            with self.assertRaises(ValueError):
                copydays_records(root)

    def test_missing_buckets_count_as_misses_and_union_counts_once(self):
        truth = np.eye(2, dtype=bool)
        scores = np.ones((2, 2))
        mask = np.array([[True, True], [False, False]])
        rows = list(sweep("strong", truth, scores * 0, scores, mask, mask))
        combined = next(r for r in rows if r["method"] == "union")
        self.assertEqual((combined["tp"], combined["fp"], combined["fn"]), (1, 1, 1))
        self.assertEqual(combined["recall"], .5)
        self.assertTrue(all(r["recall_p95"] == "" for r in summarize(rows)))

    def test_distance_pass_needs_mih_collision_and_cosine_needs_simhash(self):
        truth = np.eye(2, dtype=bool)
        d = np.array([[40, 40], [40, 0]])
        c = np.array([[.99, .0], [.0, .1]])
        rows = list(sweep("control_crop", truth, d, c, truth, ~truth))
        row = next(r for r in rows if r["method"] == "union" and r["hd_max"] == 7)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (1, 0, 1))
        self.assertEqual(row["source"], "control")


class ReadViewTests(unittest.TestCase):
    def test_malformed_and_unrelated_csv_and_wrong_probe_are_ignored(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            self.assertEqual(experiments(p), {"source": "none", "runs": []})
            (p / "other.csv").write_text("private\n123\n")
            (p / "e02_measured_s.csv").write_text(
                "b,r,m,recall,cand_rate\n8,4,0,.9,.2\n8,4,1,.95,.3\n1,4,0,nan,1\n")
            (p / "params_grid_s.csv").write_text("b,r,R_hat,C_hat\n8,4,.91,.22\n")
            runs = experiments(p)["runs"]
            self.assertEqual(len(runs), 1)
            self.assertEqual((runs[0]["R_hat"], runs[0]["recall"]), (.91, .9))

    def test_gallery_only_serves_registered_files(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            for i in [1, 2, 3]:
                Image.new("RGB", (10, 10)).save(p / f"{i}.jpg")
            pair = {side: {"image_id": str(i), "thumbnail_url": f"/media/duplicates/{i}.jpg"}
                    for i, side in enumerate(("left", "right"), 1)}
            (p / "pairs.json").write_text(json.dumps({"pairs": [pair]}))
            self.assertEqual(set(DuplicateGallery(p).files), {"duplicates/1.jpg", "duplicates/2.jpg"})
            pair["left"]["image_id"] = "../3"
            (p / "pairs.json").write_text(json.dumps({"pairs": [pair]}))
            with self.assertRaises(ValueError):
                DuplicateGallery(p)
