"""A-6 acceptance: the ground-truth payload must match contract 16.4.

Checks the five required fields, that the query itself is never returned, that
the positives' cosines really are positive-similarity samples, and that the
faiss cross-check (when available) agrees on the top-k id sets.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.brute_force import (
    align_ground_truth,
    compare_with_faiss,
    evaluate,
    jaccard_topk,
    save_ground_truth,
)

REQUIRED_FIELDS = {"qids", "topk_ids", "topk_scores", "pos_cos", "all_cos_sample"}


def synthetic_library(rows=120, dim=16, groups=20, seed=0):
    """L2-normalized vectors in tight groups, so neighbours are well defined."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((groups, dim))
    ids = np.arange(1_000, 1_000 + rows, dtype=np.int64)
    labels = np.full(rows, -1, dtype=np.int32)
    is_query = np.zeros(rows, dtype=bool)
    vectors = np.empty((rows, dim), dtype=np.float32)
    cursor = 0
    for group in range(groups):
        members = min(6, rows - cursor)
        if members <= 0:
            break
        noise = 0.05 * rng.standard_normal((members, dim))
        block = centres[group][None, :] + noise
        vectors[cursor:cursor + members] = block / np.linalg.norm(block, axis=1, keepdims=True)
        labels[cursor:cursor + members] = group
        is_query[cursor] = True                      # first member of each group
        cursor += members
    rest = rows - cursor
    if rest > 0:
        block = rng.standard_normal((rest, dim))
        vectors[cursor:] = block / np.linalg.norm(block, axis=1, keepdims=True)
        labels[cursor:] = -1                          # interference
    return vectors, ids, labels, is_query


class GroundTruthPayloadTests(unittest.TestCase):
    def setUp(self):
        self.matrix, self.ids, self.groups, self.is_query = synthetic_library()
        self.result = evaluate(self.matrix, self.ids, self.groups, self.is_query, topk=10)

    def test_payload_has_the_contract_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_ground_truth(Path(tmp) / "gt_topk_s.npz", self.result)
            with np.load(path) as data:
                self.assertEqual(set(data.files), REQUIRED_FIELDS)

    def test_shapes_and_dtypes(self):
        queries = int(self.is_query.sum())
        self.assertEqual(self.result["qids"].shape, (queries,))
        self.assertEqual(self.result["topk_ids"].shape, (queries, 10))
        self.assertEqual(self.result["topk_scores"].shape, (queries, 10))
        self.assertEqual(self.result["topk_ids"].dtype, np.int64)
        self.assertEqual(self.result["topk_scores"].dtype, np.float32)

    def test_query_never_returns_itself(self):
        for query, row in zip(self.result["qids"], self.result["topk_ids"]):
            self.assertNotIn(int(query), set(int(value) for value in row))

    def test_scores_are_sorted_descending(self):
        for row in self.result["topk_scores"]:
            self.assertTrue(np.all(np.diff(row) <= 1e-6))

    def test_cosine_distributions_are_collected(self):
        pos_cos = self.result["pos_cos"]
        all_cos = self.result["all_cos_sample"]
        self.assertGreater(pos_cos.size, 0)
        self.assertGreater(all_cos.size, 0)
        self.assertTrue(np.all(np.isfinite(pos_cos)) and np.all(np.isfinite(all_cos)))
        # 组内正例的余弦应该明显高于随机对
        self.assertGreater(float(pos_cos.mean()), float(all_cos.mean()))

    def test_map_is_high_for_tight_groups(self):
        self.assertGreater(self.result["mAP"], 0.85)


class FaissCrossCheckTests(unittest.TestCase):
    def test_faiss_agrees_on_topk_when_available(self):
        matrix, ids, groups, is_query = synthetic_library(rows=80, dim=12)
        result = evaluate(matrix, ids, groups, is_query, topk=5)
        check = compare_with_faiss(
            matrix, ids, np.flatnonzero(is_query), result["topk_ids"], 5
        )
        if not check["available"]:
            self.skipTest("faiss-cpu 未安装")
        self.assertEqual(check["min_overlap"], 1.0, "与 faiss 的 top-k 必须一致")


class JaccardGroundTruthTests(unittest.TestCase):
    def test_jaccard_topk_excludes_self_and_returns_shape(self):
        matrix, ids, groups, is_query = synthetic_library(rows=40, dim=8)
        query_rows = np.flatnonzero(is_query)
        topk = 5
        found = jaccard_topk(matrix, query_rows, topk=topk, quant=50)
        self.assertEqual(found.shape, (query_rows.size, topk))
        for position, row in enumerate(query_rows):
            self.assertNotIn(int(row), set(int(value) for value in found[position]))


class AlignmentTests(unittest.TestCase):
    def test_reorders_ground_truth_to_feature_order(self):
        ids = np.array([30, 10, 20], dtype=np.int64)
        gt_ids = np.array([10, 20, 30], dtype=np.int64)
        groups = np.array([1, 2, 3], dtype=np.int32)
        is_query = np.array([False, True, False])
        aligned_groups, aligned_query = align_ground_truth(ids, gt_ids, groups, is_query)
        np.testing.assert_array_equal(aligned_groups, [3, 1, 2])
        np.testing.assert_array_equal(aligned_query, [False, False, True])

    def test_missing_feature_id_is_reported(self):
        with self.assertRaises(SystemExit):
            align_ground_truth(
                np.array([1, 99], dtype=np.int64),
                np.array([1], dtype=np.int64),
                np.array([0], dtype=np.int32),
                np.array([True]),
            )


if __name__ == "__main__":
    unittest.main()
