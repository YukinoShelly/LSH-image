"""B-8: the synthetic tier must obey handbook 5.3's two constraints at once.

"10^6 records" and "at most 5 copies per original" cannot both hold with fewer
than 200,000 originals, so the interesting behaviour is what the generator does
when they conflict: it must honour the copy limit and report the shortfall.  The
tests pin that, plus the perturbation's own properties (unit norm, closeness to
the original, per-image determinism) and the Spark/NumPy equality that B-3 uses
for its signatures.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prep.synth_features import (
    DEFAULT_COPIES,
    DEFAULT_TARGET,
    SIGMA_RANGE,
    SYNTH_ID_PREFIX,
    SynthPlan,
    copy_count,
    perturbed_copies,
    plan,
    synthesise,
)

try:
    import pyspark                                        # noqa: F401
    from common.spark_session import create_context
    PYSPARK_AVAILABLE = True
except ImportError:                                       # pragma: no cover
    PYSPARK_AVAILABLE = False

DIM = 8
ORIGINALS = 12
PARTITIONS = 4


class PlanTest(unittest.TestCase):
    def test_the_handbook_numbers(self):
        self.assertEqual(DEFAULT_COPIES, 5)
        self.assertEqual(DEFAULT_TARGET, 1_000_000)
        self.assertEqual(SIGMA_RANGE, (0.3, 0.5))

    def test_the_copy_limit_wins_when_it_is_the_binding_constraint(self):
        result = plan(32_098, 1_000_000, 5)
        self.assertEqual(result.records, 32_098 * 5)
        self.assertTrue(result.capped)
        self.assertEqual(result.shortfall, 1_000_000 - 32_098 * 5)
        self.assertEqual(result.originals_needed, 200_000)

    def test_a_small_target_is_reached_exactly(self):
        result = plan(1000, 2500, 5)
        self.assertEqual(result.records, 2500)
        self.assertFalse(result.capped)
        self.assertEqual(result.shortfall, 0)

    def test_copies_spread_evenly(self):
        result = plan(3, 7, 5)
        self.assertEqual((result.base, result.remainder), (2, 1))
        self.assertEqual(result.records, 7)

    def test_no_original_exceeds_the_copy_limit(self):
        for originals in (3, 7, 32_098):
            for target in (1, 5, 100, 1_000_000):
                result = plan(originals, target, 5)
                self.assertLessEqual(result.base + (1 if result.remainder else 0),
                                     result.copies)

    def test_copies_per_original_add_up(self):
        result = plan(ORIGINALS, 40, 5)
        total = sum(copy_count(position, result) for position in range(result.originals))
        self.assertEqual(total, result.records)

    def test_the_extra_copy_goes_to_the_first_originals(self):
        result = plan(10, 23, 5)
        self.assertEqual([copy_count(p, result) for p in range(10)],
                         [3, 3, 3, 2, 2, 2, 2, 2, 2, 2])

    def test_rejects_impossible_inputs(self):
        with self.assertRaises(ValueError):
            plan(0)
        with self.assertRaises(ValueError):
            plan(10, copies=0)
        with self.assertRaises(ValueError):
            plan(10, target=-1)

    def test_describe_is_json_friendly(self):
        described = plan(100, 1000, 5).describe()
        self.assertEqual(described["records"], 500)
        self.assertTrue(described["capped_by_copy_limit"])


def unit(count=ORIGINALS, dim=DIM, seed=0):
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((count, dim))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    ids = [10_000_000 + index for index in range(count)]
    return ids, matrix.astype(np.float32)


class PerturbationTest(unittest.TestCase):
    def test_yields_the_requested_number_of_copies(self):
        ids, matrix = unit()
        self.assertEqual(len(list(perturbed_copies(matrix[0], ids[0], 5))), 5)
        self.assertEqual(list(perturbed_copies(matrix[0], ids[0], 0)), [])

    def test_every_copy_is_unit_norm(self):
        ids, matrix = unit()
        for copy in perturbed_copies(matrix[0], ids[0], 5):
            self.assertAlmostEqual(float(np.linalg.norm(copy)), 1.0, places=5)

    def test_a_copy_is_correlated_with_its_original_but_not_a_duplicate(self):
        """What sigma means, measured at the real dimension rather than a toy one.

        ``cos = (1 + sigma*e.x) / ||x + sigma*e||`` and ``||sigma*e||`` grows as
        ``sigma * sqrt(dim)``.  At dim=8 with sigma=0.5 the noise norm is 1.41
        against a unit vector, so an individual copy can even come out
        anti-correlated (-0.17 was observed).  At the real dim=256 the mean lands
        near 0.13: clearly positive, far above the 0.001 random baseline, and
        nowhere near a near-duplicate -- which is worth knowing, because it means
        the "<= 5 copies" rule is guarding less than the handbook assumes.
        """
        rng = np.random.default_rng(0)
        big = rng.standard_normal((20, 256))
        big /= np.linalg.norm(big, axis=1, keepdims=True)
        cosines = []
        for position in range(20):
            for copy in perturbed_copies(big[position], 1_000_000 + position, 5):
                cosines.append(float(copy @ big[position]))
        mean = float(np.mean(cosines))
        self.assertGreater(mean, 0.05, "至少还有正相关，不是随机向量")
        self.assertLess(mean, 0.35, "在 256 维上它已经不是近重复")
        self.assertLess(np.linalg.norm(big[0] - next(iter(
            perturbed_copies(big[0], 1_000_000, 1)))), 2.0, "但也没有跑到另一个半球")

    def test_copies_are_not_identical(self):
        ids, matrix = unit()
        copies = [tuple(copy) for copy in perturbed_copies(matrix[0], ids[0], 5)]
        self.assertEqual(len(set(copies)), 5)

    def test_deterministic_for_the_same_seed_and_id(self):
        ids, matrix = unit()
        first = list(perturbed_copies(matrix[0], ids[0], 3, seed=7))
        second = list(perturbed_copies(matrix[0], ids[0], 3, seed=7))
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)

    def test_the_seed_changes_the_copies(self):
        ids, matrix = unit()
        first = next(iter(perturbed_copies(matrix[0], ids[0], 1, seed=7)))
        second = next(iter(perturbed_copies(matrix[0], ids[0], 1, seed=8)))
        self.assertFalse(np.array_equal(first, second))

    def test_different_images_get_different_copies(self):
        ids, matrix = unit()
        first = next(iter(perturbed_copies(matrix[0], ids[0], 1, seed=7)))
        second = next(iter(perturbed_copies(matrix[1], ids[1], 1, seed=7)))
        self.assertFalse(np.array_equal(first, second))


class SynthesiseTest(unittest.TestCase):
    def setUp(self):
        self.ids, self.matrix = unit()
        self.plan = plan(ORIGINALS, 40, DEFAULT_COPIES)

    def test_record_count_matches_the_plan(self):
        out_ids, out_matrix = synthesise(self.ids, self.matrix, self.plan)
        self.assertEqual(len(out_ids), self.plan.records)
        self.assertEqual(out_matrix.shape, (self.plan.records, DIM))

    def test_ids_are_unique_and_in_the_synthetic_range(self):
        out_ids, _ = synthesise(self.ids, self.matrix, self.plan)
        self.assertEqual(len(set(out_ids.tolist())), len(out_ids))
        self.assertGreaterEqual(int(out_ids.min()), SYNTH_ID_PREFIX)
        self.assertLess(int(out_ids.max()), SYNTH_ID_PREFIX + ORIGINALS * DEFAULT_COPIES)
        self.assertLess(int(out_ids.max()), 10 * 10**7,
                        "合成 id 必须落在前缀 9 的区间里")

    def test_every_output_vector_is_unit_norm(self):
        _, out_matrix = synthesise(self.ids, self.matrix, self.plan)
        norms = np.linalg.norm(out_matrix, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-5))

    def test_is_deterministic(self):
        first_ids, first_matrix = synthesise(self.ids, self.matrix, self.plan, seed=3)
        second_ids, second_matrix = synthesise(self.ids, self.matrix, self.plan, seed=3)
        np.testing.assert_array_equal(first_ids, second_ids)
        np.testing.assert_array_equal(first_matrix, second_matrix)

    def test_an_empty_plan_generates_nothing(self):
        empty = SynthPlan(originals=ORIGINALS, target=0, copies=5, records=0,
                          base=0, remainder=0, capped=False)
        out_ids, out_matrix = synthesise(self.ids, self.matrix, empty)
        self.assertEqual(len(out_ids), 0)


@unittest.skipUnless(PYSPARK_AVAILABLE, "需要 pyspark 才能验证分布式合成")
class SparkSynthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.config = load_config_for(cls.root)
        cls.context = create_context(cls.config, master=f"local[{PARTITIONS}]")

    @classmethod
    def tearDownClass(cls):
        cls.context.stop()
        cls._tmp.cleanup()

    def test_rdd_matches_the_numpy_reference_exactly(self):
        from data_prep.synth_features import synthesise_rdd

        ids, matrix = unit()
        plan_obj = plan(ORIGINALS, 40, DEFAULT_COPIES)
        rows = [(int(image_id), vector) for image_id, vector in zip(ids, matrix)]
        source = self.context.parallelize(rows, PARTITIONS)

        got = synthesise_rdd(source, plan_obj, seed=5).collect()
        expected_ids, expected_matrix = synthesise(ids, matrix, plan_obj, seed=5)

        self.assertEqual(sorted(image_id for image_id, _ in got),
                         sorted(expected_ids.tolist()))
        by_id = {int(image_id): vector for image_id, vector in got}
        for image_id, vector in zip(expected_ids.tolist(), expected_matrix):
            np.testing.assert_allclose(by_id[image_id], vector, rtol=1e-6, atol=1e-6)

    def test_output_is_independent_of_the_partitioning(self):
        from data_prep.synth_features import synthesise_rdd

        ids, matrix = unit()
        plan_obj = plan(ORIGINALS, 40, DEFAULT_COPIES)
        rows = [(int(image_id), vector) for image_id, vector in zip(ids, matrix)]
        one = dict(synthesise_rdd(self.context.parallelize(rows, 1), plan_obj,
                                  seed=5).collect())
        many = dict(synthesise_rdd(self.context.parallelize(rows, PARTITIONS), plan_obj,
                                   seed=5).collect())
        self.assertEqual(set(one), set(many))
        for image_id in one:
            np.testing.assert_allclose(one[image_id], many[image_id], rtol=1e-6)

    def test_write_synth_uses_the_contract_schema(self):
        import pyarrow.parquet as pq

        from data_prep.synth_features import synthesise_rdd, write_synth

        ids, matrix = unit()
        plan_obj = plan(ORIGINALS, 30, DEFAULT_COPIES)
        rows = [(int(image_id), vector) for image_id, vector in zip(ids, matrix)]
        rdd = synthesise_rdd(self.context.parallelize(rows, PARTITIONS), plan_obj, seed=1)
        path = self.root / "synth_xl.parquet"
        write_synth(rdd, path, batch_size=7)              # force more than one batch

        table = pq.read_table(path)
        self.assertEqual(table.column_names, ["id", "vec"])
        self.assertEqual(table.num_rows, plan_obj.records)
        self.assertEqual(table.schema.field("id").type, "int64")
        vector_type = str(table.schema.field("vec").type)
        self.assertTrue(vector_type.startswith("list<"), vector_type)
        self.assertIn("float", vector_type)


def load_config_for(root: Path):
    from common.config import Config

    return Config(
        seed=20240601, tier="S",
        tiers={"S": ["holidays"], "M": ["holidays"], "L": ["holidays"]},
        paths={
            "data_root": root / "data",
            "results_root": root / "results",
            "features_dir": root / "data" / "features",
            "figures_dir": root / "figures",
        },
        feature={"model": "dinov2", "whiten_dim": 256},
        simhash={"bands": 4, "rows": 3, "multiprobe_m": 1, "family": "simhash"},
        minhash={"hashes": 16, "bands": 4, "rows": 4, "quant": 100, "family": "minhash"},
        mih={"segments": 8},
        index={"partitions": PARTITIONS, "bucket_cap": 0, "cache": True},
        query={"topk": 100, "chunk": 8},
    )


if __name__ == "__main__":
    unittest.main()
