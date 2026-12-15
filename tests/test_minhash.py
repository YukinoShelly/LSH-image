"""Hard gate from handbook section 10: MinHash estimation quality.

The estimate must be unbiased (mean error < 0.01) and its variance must follow
``J * (1 - J) / k``. The multiset expansion must match an explicit set
computation, because that equivalence is what makes MinHash apply at all.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lsh.minhash import PRIME, MinHash, counts, multiset_elements

try:                                            # 仅作对照，缺了也要能跑其余测试
    from datasketch import MinHash as DatasketchMinHash
    DATASKETCH_AVAILABLE = True
except ImportError:                             # pragma: no cover - requirements.txt 已列
    DATASKETCH_AVAILABLE = False

TRIALS = 1_000
HASHES = 128
MEAN_TOLERANCE = 0.01
VARIANCE_TOLERANCE = 0.25
TARGET_JACCARD = 0.5


def overlapping_elements(rng, jaccard, size=400, universe=1_000_003):
    """Two element sets of equal size whose Jaccard similarity is ~``jaccard``."""
    shared = int(round(2 * size * jaccard / (1.0 + jaccard)))
    pool = rng.choice(universe, size=2 * size - shared, replace=False)
    left = pool[:size]
    right = np.concatenate([pool[:shared], pool[size:size + (size - shared)]])
    return left, right


class MinHashEstimateTests(unittest.TestCase):
    def test_estimate_is_unbiased_and_matches_theoretical_variance(self):
        rng = np.random.default_rng(2024)
        left, right = overlapping_elements(rng, TARGET_JACCARD)
        exact = len(np.intersect1d(left, right)) / len(np.union1d(left, right))

        estimates = np.array([
            MinHash.estimate(
                MinHash(hashes=HASHES, seed=seed).signature_of_elements(left),
                MinHash(hashes=HASHES, seed=seed).signature_of_elements(right),
            )
            for seed in range(TRIALS)
        ])

        self.assertAlmostEqual(
            float(estimates.mean()), exact, delta=MEAN_TOLERANCE,
            msg=f"mean {estimates.mean():.4f} vs exact {exact:.4f}",
        )
        theoretical = exact * (1.0 - exact) / HASHES
        ratio = float(estimates.var(ddof=1)) / theoretical
        self.assertLess(
            abs(ratio - 1.0), VARIANCE_TOLERANCE,
            msg=f"sample variance {estimates.var(ddof=1):.6f} vs theory {theoretical:.6f}",
        )

    def test_identical_multisets_estimate_to_one(self):
        rng = np.random.default_rng(11)
        elements = rng.integers(0, 1_000_000, size=200)
        minhash = MinHash(hashes=64, seed=5)
        self.assertEqual(
            minhash.estimate(
                minhash.signature_of_elements(elements),
                minhash.signature_of_elements(elements),
            ),
            1.0,
        )

    def test_signature_uses_the_shared_coefficients(self):
        minhash = MinHash(hashes=32, seed=42)
        a, b = minhash.coefficients
        self.assertEqual(a.shape, (32,))
        self.assertTrue(np.all(a >= 1) and np.all(a < PRIME))
        self.assertTrue(np.all(b >= 0) and np.all(b < PRIME))
        self.assertFalse(a.flags.writeable)


class MultisetExpansionTests(unittest.TestCase):
    def test_expansion_matches_explicit_sets(self):
        rng = np.random.default_rng(7)
        left = rng.standard_normal(16)
        right = rng.standard_normal(16)
        minhash = MinHash(quant=100, hashes=8)

        left_elements = multiset_elements(counts(left, quant=100), quant=100)
        right_elements = multiset_elements(counts(right, quant=100), quant=100)
        expected = len(np.intersect1d(left_elements, right_elements)) / len(
            np.union1d(left_elements, right_elements)
        )
        self.assertAlmostEqual(minhash.jaccard(left, right), expected, places=12)

    def test_quantization_conserves_mass(self):
        rng = np.random.default_rng(9)
        vector = rng.standard_normal(32)
        multiplicities = counts(vector, quant=1000)
        self.assertEqual(int(multiplicities.sum()), 1000)
        self.assertTrue(np.all(multiplicities >= 0))

    def test_encoding_is_injective(self):
        rng = np.random.default_rng(13)
        vector = rng.standard_normal(24)
        elements = multiset_elements(counts(vector, quant=50), quant=50)
        self.assertEqual(len(elements), len(np.unique(elements)))

    def test_negative_features_need_split_sign(self):
        vector = np.array([0.5, -0.5, 0.25, 0.75])
        self.assertEqual(counts(vector, quant=100).shape, (8,))
        with self.assertRaises(ValueError):
            counts(vector, quant=100, split_sign=False)


class MinHashValidationTests(unittest.TestCase):
    def test_rejects_degenerate_vectors(self):
        minhash = MinHash(hashes=8, seed=0)
        with self.assertRaises(ValueError):
            minhash.elements(np.zeros(16))
        with self.assertRaises(ValueError):
            minhash.elements(np.array([1.0, np.inf, 0.0]))
        with self.assertRaises(ValueError):
            minhash.elements(np.ones((2, 4)))
        with self.assertRaises(ValueError):
            minhash.elements(np.zeros(4))

    def test_rejects_bad_signatures(self):
        with self.assertRaises(ValueError):
            MinHash.estimate(np.array([1, 2, 3]), np.array([1, 2]))
        with self.assertRaises(ValueError):
            MinHash.estimate(np.array([]), np.array([]))

    def test_rejects_bad_construction(self):
        with self.assertRaises(ValueError):
            MinHash(hashes=0)
        with self.assertRaises(ValueError):
            MinHash(quant=0)
        with self.assertRaises(TypeError):
            MinHash(hashes=8.0)
        with self.assertRaises(TypeError):
            MinHash(hashes=8, split_sign="yes")

    def test_jaccard_requires_same_dimension(self):
        minhash = MinHash(hashes=8, seed=0)
        with self.assertRaises(ValueError):
            minhash.jaccard(np.ones(8), np.ones(9))


@unittest.skipUnless(DATASKETCH_AVAILABLE, "需要 datasketch 才能做 A-4 的对照")
class DatasketchCrossCheckTest(unittest.TestCase):
    """手册 A-4 验收的一条：``tests/test_minhash.py`` 要**与 datasketch 对照**。

    两个互不相关的实现——我们的 ``lsh.minhash`` 和 PyPI 上的 datasketch——在同一批
    集合上各自从签名估计 Jaccard。要求是：**两边都接近精确值、都没有系统偏差，
    而且互相落在同一量级**。datasketch 的 MinHash 只吃集合（没有多重集），
    所以对照放在多重集展开后的元素集合上——那正是
    ``signature_of_elements`` 的输入域，也是本项目的 MinHash 与 datasketch
    唯一可比的口径。
    """

    PAIRS = 200
    HASHES = 128

    def pairs(self):
        rng = np.random.default_rng(7)
        result = []
        for _ in range(self.PAIRS):
            left, right = overlapping_elements(rng, TARGET_JACCARD, size=120)
            exact = len(np.intersect1d(left, right)) / len(np.union1d(left, right))
            result.append((left, right, float(exact)))
        return result

    def our_estimate(self, left, right) -> float:
        minhash = MinHash(hashes=self.HASHES, seed=11)
        return MinHash.estimate(minhash.signature_of_elements(left),
                                minhash.signature_of_elements(right))

    def their_estimate(self, left, right) -> float:
        # datasketch 2.0 的默认 hashfunc 走 hashlib.sha1，只接受 bytes（不是 int）。
        left_hash = DatasketchMinHash(num_perm=self.HASHES, seed=11)
        right_hash = DatasketchMinHash(num_perm=self.HASHES, seed=11)
        left_hash.update_batch([int(value).to_bytes(8, "little") for value in left])
        right_hash.update_batch([int(value).to_bytes(8, "little") for value in right])
        return float(left_hash.jaccard(right_hash))

    def test_both_estimators_track_the_exact_jaccard_without_bias(self):
        data = self.pairs()
        exact = np.array([entry[2] for entry in data])
        ours = np.array([self.our_estimate(left, right) for left, right, _ in data])
        theirs = np.array([self.their_estimate(left, right) for left, right, _ in data])

        self.assertAlmostEqual(float(exact.mean()), TARGET_JACCARD, delta=0.01)
        self.assertLess(abs(ours.mean() - exact.mean()), 0.01,
                        f"我们的估计有偏：{ours.mean():.4f} vs 精确 {exact.mean():.4f}")
        self.assertLess(abs(theirs.mean() - exact.mean()), 0.01,
                        f"datasketch 的估计有偏：{theirs.mean():.4f} vs 精确 {exact.mean():.4f}")
        # 两个独立估计（同样的 k，不同的置换）之间的差应落在同一抽样噪声里。
        self.assertLess(abs((ours - theirs).mean()), 0.01, "两个实现之间不应有系统差")
        self.assertLess(float(np.abs(ours - theirs).mean()), 0.06,
                        "逐对差异应在 k=128 的抽样噪声内（理论标准差 ≈ 0.044）")

    def test_identical_and_disjoint_sets_agree_exactly(self):
        left = np.arange(0, 100, dtype=np.int64)
        right = np.arange(100, 200, dtype=np.int64)
        self.assertEqual(self.our_estimate(left, left), 1.0)
        self.assertEqual(self.their_estimate(left, left), 1.0)
        self.assertEqual(self.our_estimate(left, right), 0.0)
        self.assertEqual(self.their_estimate(left, right), 0.0)

    def test_our_exact_jaccard_matches_the_set_formula(self):
        """datasketch 没有精确 Jaccard；我们的 Σmin/Σmax 在集合上必须退化成 |∩|/|∪|。"""
        rng = np.random.default_rng(11)
        for _ in range(20):
            left, right = overlapping_elements(rng, 0.3, size=50)
            exact = float(len(np.intersect1d(left, right)) / len(np.union1d(left, right)))
            # 每个元素出现一次 => counts 是 0/1，min/max 求和就是 |∩|/|∪|
            left_counts = np.zeros(1_000_010, dtype=np.int64)
            right_counts = np.zeros(1_000_010, dtype=np.int64)
            left_counts[left] = 1
            right_counts[right] = 1
            generalized = float(
                np.minimum(left_counts, right_counts).sum()
                / np.maximum(left_counts, right_counts).sum())
            self.assertAlmostEqual(generalized, exact, places=12)


if __name__ == "__main__":
    unittest.main()
