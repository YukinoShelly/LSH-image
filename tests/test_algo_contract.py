"""Contract-level tests for member A's package (v3.0 tasks A-1..A-7).

The per-module tests (``test_simhash``, ``test_minhash``, ``test_mih``,
``test_banding``, ``test_metrics``) check the maths. This file checks the
*contract*: the function names, arguments and deliverables that B and C code
against, per handbook section 16.3 and the A-1..A-7 tables.

Anything renamed here breaks a teammate, so these are deliberately explicit.
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lsh
from lsh.banding import minhash_band_keys
from lsh.mih import bit_sample_keys, hamming, mih_keys
from lsh.minhash import (
    generalized_jaccard,
    make_coefficients,
    minhash_signature,
    to_multiset_counts,
)
from lsh.params import (
    PARAMS_GRID_FIELDS,
    choose_params,
    p_cand,
    p_simhash,
    predict_cand_rate,
    predict_recall,
    write_params_grid_csv,
)
from lsh.simhash import SimHash, derive_seed, make_hyperplanes, project, sign_batch
from eval.metrics import candidate_rate, mean_ap, mean_std, pr_curve

try:
    from datasketch import MinHash as ReferenceMinHash
except ImportError:                     # pragma: no cover - optional reference
    ReferenceMinHash = None


class SimHashContractTests(unittest.TestCase):
    def test_three_functions_compose_like_the_class(self):
        rng = np.random.default_rng(3)
        vectors = rng.standard_normal((5, 16)).astype(np.float32)
        W = make_hyperplanes(16, 8, 6, seed=11)
        self.assertEqual(W.shape, (16, 48))
        projections = project(vectors, W)
        self.assertEqual(projections.shape, (5, 48))
        codes = sign_batch(vectors, W, 8, 6)
        self.assertEqual(codes.shape, (5, 8))
        self.assertEqual(codes.dtype, np.int64)

        simhash = SimHash(dim=16, bands=8, rows=6, seed=11)
        np.testing.assert_array_equal(codes, simhash.band_codes(vectors))
        np.testing.assert_allclose(projections, project(vectors, simhash.matrix))

    def test_single_vector_stays_one_dimensional(self):
        vector = np.ones(8, dtype=np.float32)
        W = make_hyperplanes(8, 2, 4, seed=1)
        self.assertEqual(project(vector, W).shape, (8,))

    def test_derive_seed_is_reproducible_and_parameter_sensitive(self):
        first = derive_seed(42, "simhash", 32, 8)
        self.assertEqual(first, derive_seed(42, "simhash", 32, 8))
        self.assertNotEqual(first, derive_seed(43, "simhash", 32, 8))
        self.assertNotEqual(first, derive_seed(42, "minhash", 32, 8))
        self.assertNotEqual(first, derive_seed(42, "simhash", 64, 8))
        self.assertTrue(0 <= first < (1 << 64))

    def test_derive_seed_rejects_empty(self):
        with self.assertRaises(ValueError):
            derive_seed()

    def test_no_pyspark_import_in_lsh(self):
        """Contract 16.3: A's package must not import PySpark."""
        package = Path(ROOT) / "lsh"
        for path in sorted(package.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("import pyspark", text, f"{path.name} 依赖了 PySpark")
            self.assertNotIn("from pyspark", text, f"{path.name} 依赖了 PySpark")


class ParamsContractTests(unittest.TestCase):
    def setUp(self):
        self.pos_cos = np.full(200, 0.8, dtype=np.float32)
        self.all_cos = np.concatenate(
            [np.zeros(2_000, dtype=np.float32), self.pos_cos]
        )

    def test_p_simhash_matches_the_handbook_formula(self):
        self.assertAlmostEqual(float(p_simhash(0.0)), 0.5, places=12)
        self.assertAlmostEqual(float(p_simhash(1.0)), 1.0, places=12)
        self.assertAlmostEqual(float(p_simhash(-1.0)), 0.0, places=12)

    def test_p_cand_matches_the_banding_formula(self):
        p = float(p_simhash(0.5))
        self.assertAlmostEqual(float(p_cand(p, 16, 8)), 1 - (1 - p ** 8) ** 16, places=12)
        with self.assertRaises(ValueError):
            p_cand(1.5, 16, 8)
        with self.assertRaises(ValueError):
            p_cand(-0.1, 16, 8)

    def test_predictions_are_probabilities(self):
        recall = predict_recall(self.pos_cos, 32, 8)
        cand = predict_cand_rate(self.all_cos, 32, 8)
        self.assertGreaterEqual(recall, 0.0)
        self.assertLessEqual(recall, 1.0)
        self.assertGreaterEqual(cand, 0.0)
        self.assertLessEqual(cand, 1.0)
        self.assertGreater(recall, 0.9, "cos=0.8 的正例配上 (32,8) 应能高概率进候选")

    def test_choose_params_returns_best_and_full_grid(self):
        best, grid = choose_params(self.pos_cos, self.all_cos)
        self.assertEqual(len(grid), 16, "4 个 b × 4 个 r = 16 组")
        self.assertIsNotNone(best)
        self.assertTrue(best["feasible"])
        self.assertGreaterEqual(best["recall"], 0.95)
        feasible_rates = [row["candidate_rate"] for row in grid if row["feasible"]]
        self.assertAlmostEqual(best["candidate_rate"], min(feasible_rates), places=12)

    def test_write_params_grid_csv_uses_the_agreed_header(self):
        _, grid = choose_params(self.pos_cos, self.all_cos)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "params_grid_s.csv"
            write_params_grid_csv(path, grid)
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, PARAMS_GRID_FIELDS)
                rows = list(reader)
            self.assertEqual(len(rows), 16)
            self.assertEqual(rows[0]["b"], str(grid[0]["bands"]))
            self.assertEqual(rows[0]["r"], str(grid[0]["rows"]))


class MinHashContractTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.left = rng.standard_normal(32)
        self.right = self.left * 0.7 + rng.standard_normal(32) * 0.3

    def test_counts_and_signature_shapes(self):
        counts = to_multiset_counts(self.left, 100)
        self.assertEqual(counts.shape, (64,), "split_sign 后维度翻倍")
        # 逐列四舍五入后总量会有小幅偏差，这是量化本身的误差，不是 bug
        self.assertLessEqual(abs(int(counts.sum()) - 100), 32)
        A, Bc = make_coefficients(64, seed=5)
        signature = minhash_signature(counts, A, Bc, quant=100)
        self.assertEqual(signature.shape, (64,))
        self.assertEqual(signature.dtype, np.int64)
        self.assertTrue(np.all(signature >= 0) and np.all(signature < lsh.PRIME))

    def test_generalized_jaccard_matches_minhash_estimate(self):
        jaccard = generalized_jaccard(self.left, self.right)
        self.assertGreater(jaccard, 0.0)
        self.assertLess(jaccard, 1.0)
        A, Bc = make_coefficients(256, seed=9)
        left_signature = minhash_signature(to_multiset_counts(self.left), A, Bc)
        right_signature = minhash_signature(to_multiset_counts(self.right), A, Bc)
        estimate = float((left_signature == right_signature).mean())
        self.assertLess(abs(estimate - jaccard), 0.08, f"估计 {estimate:.4f} vs 真值 {jaccard:.4f}")

    @unittest.skipUnless(ReferenceMinHash is not None, "需要 datasketch 才能做对照（pip install datasketch）")
    def test_agrees_with_datasketch_on_an_exact_set(self):
        """A-4 验收要求与 datasketch 对照：在精确集合上两边签名应给出相同的 Jaccard."""
        elements = [f"e{index}" for index in range(400)]
        left_set = set(elements[:300])
        right_set = set(elements[150:400])
        reference = ReferenceMinHash(num_perm=256, seed=1)
        for value in left_set:
            reference.update(value.encode("utf-8"))
        other = ReferenceMinHash(num_perm=256, seed=1)
        for value in right_set:
            other.update(value.encode("utf-8"))
        reference_jaccard = reference.jaccard(other)
        expected = len(left_set & right_set) / len(left_set | right_set)
        self.assertAlmostEqual(reference_jaccard, expected, delta=0.08)

        # our estimator on the same pair of sets, expressed as multiplicity vectors
        left_counts = np.zeros(len(elements), dtype=np.int64)
        right_counts = np.zeros(len(elements), dtype=np.int64)
        for index, value in enumerate(elements):
            left_counts[index] = 1 if value in left_set else 0
            right_counts[index] = 1 if value in right_set else 0
        A, Bc = make_coefficients(256, seed=1)
        ours = float(
            (
                minhash_signature(left_counts, A, Bc, quant=len(elements))
                == minhash_signature(right_counts, A, Bc, quant=len(elements))
            ).mean()
        )
        self.assertAlmostEqual(ours, expected, delta=0.08)
        self.assertAlmostEqual(ours, reference_jaccard, delta=0.1)


class MIHContractTests(unittest.TestCase):
    def test_hamming_and_mih_keys(self):
        left, right = 0b1010, 0b1000
        self.assertEqual(hamming(left, right), 1)
        self.assertEqual(hamming(left, left), 0)

        code = 0
        for segment in range(8):
            code |= (segment + 1) << (segment * 8)
        keys = mih_keys(code, segments=8)
        self.assertEqual(len(keys), 8)
        self.assertEqual(len(set(keys)), 8)

    def test_bit_sample_keys_count_and_range(self):
        rng = np.random.default_rng(5)
        code = int(rng.integers(0, 1 << 64, dtype=np.uint64))
        indices = rng.choice(64, size=32, replace=False)
        keys = bit_sample_keys(code, indices, bands=4, rows=8)
        self.assertEqual(len(keys), 4)
        self.assertEqual(len(set(keys)), 4, "同一次查询的带键不应重复")
        for band, key in enumerate(keys):
            self.assertEqual(key >> 8, band, "带号必须位于高位")
            self.assertLess(key & 0xFF, 256)

    def test_bit_sample_keys_are_stable_for_equal_bits(self):
        indices = list(range(8))
        self.assertEqual(
            bit_sample_keys(0b1111_1111, indices, bands=1, rows=8),
            bit_sample_keys(0b1111_1111, indices, bands=1, rows=8),
        )
        self.assertEqual(bit_sample_keys(0b1111_1111, indices, bands=1, rows=8), [255])

    def test_bit_sample_keys_validation(self):
        with self.assertRaises(ValueError):
            bit_sample_keys(0, [0, 1], bands=2, rows=4)          # 索引数量不符
        with self.assertRaises(ValueError):
            bit_sample_keys(0, [0, 70], bands=1, rows=2)         # 索引越界
        with self.assertRaises(TypeError):
            bit_sample_keys(0, [0.5, 1], bands=1, rows=2)


class MetricsContractTests(unittest.TestCase):
    def test_mean_ap_alias(self):
        self.assertAlmostEqual(mean_ap([[1, 2], [3, 4]], [{1, 2}, {4, 9}]),
                               0.5 * (1.0 + 0.25))

    def test_candidate_rate(self):
        self.assertAlmostEqual(candidate_rate([100, 200, 300], 10_000), 0.02)
        with self.assertRaises(ValueError):
            candidate_rate([1], 0)
        with self.assertRaises(ValueError):
            candidate_rate([-1], 10)

    def test_pr_curve_reports_recall_at_precision_095_and_best_f1(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        labels = np.array([1, 1, 0, 1, 0])
        curve = pr_curve(scores, labels, taus=[0.5, 0.7, 0.85, 0.95])
        self.assertEqual(len(curve["curve"]), 4)
        # 只有 tau=0.85（只收 0.9 那一个正例）能达到 P=1.0，此时召回 1/3；
        # tau=0.5/0.7 会带进负例，精度低于 0.95，不计入
        self.assertAlmostEqual(curve["max_recall_at_precision_095"], 1 / 3, places=6)
        self.assertIn("tau", curve["best_f1"])
        self.assertGreater(curve["best_f1"]["f1"], 0.0)

    def test_pr_curve_validation(self):
        with self.assertRaises(ValueError):
            pr_curve([], [], [0.5])
        with self.assertRaises(ValueError):
            pr_curve([0.5, 0.4], [1, 2], [0.5])

    def test_mean_std(self):
        mean, std = mean_std([1.0, 2.0, 3.0])
        self.assertAlmostEqual(mean, 2.0)
        self.assertAlmostEqual(std, 1.0)
        self.assertEqual(mean_std([4.0]), (4.0, 0.0))


if __name__ == "__main__":
    unittest.main()
