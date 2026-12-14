"""PCA whitening must centre, decorrelate and keep unit norms (handbook 5.2)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.whiten import (
    Whitening,
    fit,
    l2_normalize,
    mean_pairwise_cosine,
    transform,
)

try:
    import pyspark
except ImportError:                     # pragma: no cover - optional
    pyspark = None


def synthetic_features(rows=600, dim=32, seed=0):
    """Anisotropic data with a shared mean direction, like real deep features."""
    rng = np.random.default_rng(seed)
    scales = np.linspace(3.0, 0.2, dim)
    shared = rng.standard_normal(dim)
    data = rng.standard_normal((rows, dim)) * scales + shared * 2.0
    return l2_normalize(data)


class WhiteningFitTests(unittest.TestCase):
    def setUp(self):
        self.data = synthetic_features()
        self.fitted = fit(self.data, dim=16)

    def test_outputs_are_centred_and_unit_norm(self):
        out = transform(self.data, self.fitted)
        self.assertEqual(out.shape, (self.data.shape[0], 16))
        norms = np.linalg.norm(out, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)
        # The centring happens before the final L2 normalization, so per-row
        # rescaling leaves a small residual mean; what matters is that it is an
        # order of magnitude below the pre-whitening shared direction.
        before = np.abs(self.data.mean(axis=0)).max()
        after = np.abs(out.mean(axis=0)).max()
        self.assertLess(after, 0.02)
        self.assertLess(after, before / 3)

    def test_whitened_covariance_is_nearly_isotropic(self):
        out = transform(self.data, self.fitted)
        covariance = np.cov(out, rowvar=False)
        diagonal = np.diag(covariance)
        # every whitened direction should carry a comparable amount of variance
        self.assertLess(diagonal.max() / diagonal.min(), 1.25)
        off_diagonal = covariance - np.diag(diagonal)
        self.assertLess(float(np.abs(off_diagonal).max()), 0.02)

    def test_shared_direction_is_removed(self):
        before = mean_pairwise_cosine(self.data)
        after = mean_pairwise_cosine(transform(self.data, self.fitted))
        self.assertGreater(before, 0.1, "深度特征本来应该共享一个共同方向")
        self.assertLess(abs(after), 0.05, "白化后随机对的余弦应接近 0")

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            fit(np.empty((0, 8)))
        with self.assertRaises(ValueError):
            fit(np.zeros((4, 8)))          # 没有方差，白化无意义
        with self.assertRaises(ValueError):
            fit(np.array([[1.0, np.nan], [1.0, 2.0]]))
        with self.assertRaises(ValueError):
            self.fitted.transform(np.ones(3))

    def test_save_and_load_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = self.fitted.save(Path(tmp), "unit")
            loaded = Whitening.load(path)
            np.testing.assert_array_equal(loaded.mean, self.fitted.mean)
            np.testing.assert_array_equal(loaded.projection, self.fitted.projection)
            self.assertEqual(loaded.train_rows, self.fitted.train_rows)
            np.testing.assert_allclose(
                loaded.transform(self.data[:3]), self.fitted.transform(self.data[:3])
            )

    def test_metadata(self):
        info = self.fitted.to_dict()
        self.assertEqual(info["input_dim"], 32)
        self.assertEqual(info["output_dim"], 16)
        self.assertEqual(info["train_rows"], self.data.shape[0])
        self.assertGreater(info["top_eigenvalue"], info["bottom_eigenvalue"])


class L2NormalizeTests(unittest.TestCase):
    def test_rows_become_unit_norm(self):
        out = l2_normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
        np.testing.assert_allclose(out[0], [0.6, 0.8])
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0)

    def test_single_vector_keeps_its_shape(self):
        out = l2_normalize(np.array([3.0, 4.0]))
        self.assertEqual(out.shape, (2,))

    def test_rejects_zero_vector(self):
        with self.assertRaises(ValueError):
            l2_normalize(np.array([[0.0, 0.0], [1.0, 0.0]]))


@unittest.skipUnless(pyspark is not None, "需要 pyspark 才能验证分布式白化与单机一致")
class DistributedWhiteningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        import sys

        from pyspark import SparkConf, SparkContext

        # Executors must use this interpreter, otherwise they fall back to the
        # system python which has no numpy. The environment variable is what
        # actually drives the worker command; setting it in SparkConf is not
        # enough (verified on PySpark 3.5).
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        conf = SparkConf().setMaster("local[2]").setAppName("whiten-test")
        conf.set("spark.ui.enabled", "false")
        conf.set("spark.pyspark.python", sys.executable)
        conf.set("spark.pyspark.driver.python", sys.executable)
        cls.sc = SparkContext(conf=conf)
        cls.sc.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.sc.stop()

    def test_spark_fit_matches_single_process(self):
        from features.whiten import fit_spark

        data = synthetic_features(rows=400, dim=24, seed=3)
        reference = fit(data, dim=12)
        pairs = self.sc.parallelize(list(enumerate(data)), 4)
        distributed = fit_spark(self.sc, pairs, dim=12, partitions=4)

        self.assertEqual(distributed.train_rows, reference.train_rows)
        np.testing.assert_allclose(distributed.mean, reference.mean, atol=1e-4)
        np.testing.assert_allclose(distributed.projection, reference.projection, atol=1e-4)
        np.testing.assert_allclose(
            distributed.transform(data[:5]), reference.transform(data[:5]), atol=1e-4
        )

    def test_transform_rdd_matches_numpy(self):
        from features.whiten import fit_spark, transform_rdd

        data = synthetic_features(rows=200, dim=16, seed=5)
        pairs = self.sc.parallelize(list(enumerate(data)), 2)
        fitted = fit_spark(self.sc, pairs, dim=8)
        out = transform_rdd(self.sc, pairs, fitted).collect()
        expected = fitted.transform(data)
        self.assertEqual(len(out), len(expected))
        for (key, vector), row in zip(out, expected):
            np.testing.assert_allclose(vector, row, atol=1e-5)


class SklearnParityTests(unittest.TestCase):
    """B-2 acceptance: agree with ``sklearn`` PCA(whiten=True) up to rotation/sign.

    Whitened spaces are only defined up to an orthogonal transform, so the two
    results cannot be compared elementwise. They *can* be compared through the
    Gram matrix (pairwise cosines), which is invariant to that rotation.
    """

    @classmethod
    def setUpClass(cls):
        try:
            from sklearn.decomposition import PCA
        except ImportError:                       # pragma: no cover - optional
            raise unittest.SkipTest("需要 scikit-learn 才能做白化对照")
        cls.PCA = PCA

    def test_gram_matrix_matches_sklearn(self):
        data = synthetic_features(rows=400, dim=24, seed=11)
        ours = fit(data, dim=12)
        ours_z = transform(data, ours)
        reference = self.PCA(n_components=12, whiten=True).fit_transform(
            data.astype(np.float64)
        )
        reference_z = reference / np.linalg.norm(reference, axis=1, keepdims=True)
        sample = slice(0, 150)
        gram_ours = ours_z[sample] @ ours_z[sample].T
        gram_ref = reference_z[sample] @ reference_z[sample].T
        np.testing.assert_allclose(
            gram_ours, gram_ref, atol=2e-3,
            err_msg="白化结果应与 sklearn PCA(whiten=True) 在旋转/符号意义下一致",
        )

    def test_output_covariance_is_identity_like(self):
        data = synthetic_features(rows=300, dim=20, seed=13)
        whitened = transform(data, fit(data, dim=10))
        covariance = np.cov(whitened, rowvar=False)
        eigenvalues = np.linalg.eigvalsh(covariance)
        # After the final L2 normalization the covariance is no longer exactly
        # identity, and 300 samples over 10 dimensions is a noisy estimate, so
        # only the order of magnitude is asserted here; the strict isotropy check
        # lives in WhiteningFitTests on a larger sample.
        self.assertLess(float(eigenvalues.max() / eigenvalues.min()), 2.5,
                        "白化后各方向的方差应处于同一量级")


if __name__ == "__main__":
    unittest.main()

