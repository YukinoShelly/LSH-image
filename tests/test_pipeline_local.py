"""B-3 must agree with the single-process reference bit for bit.

Handbook B-4 names ``tests/test_pipeline_local.py`` as the acceptance file for the
distributed pipeline; it is used here for B-3 already, because the index is where
the band keys are produced and everything downstream (query, near-duplicate,
connected components) is wrong if they are wrong.

The strategy: build the same signatures twice -- Spark ``mapPartitions`` and
plain NumPy loops over ``lsh/`` -- and require identical ``(band_key, id)`` sets.
Any divergence (a different hyperplane draw, a wrong band fold, a float32
projection flip) shows up immediately.
"""

import csv
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import Config
from pipeline.build_index import (
    BUCKET_STATS_FIELDS,
    IndexParams,
    build_index,
    params_from_config,
    summarise_sizes,
    write_bucket_stats,
)

try:
    import pyspark                                        # noqa: F401
    from common.spark_session import create_context
    PYSPARK_AVAILABLE = True
except ImportError:                                       # pragma: no cover
    PYSPARK_AVAILABLE = False

DIM = 8
IMAGES = 24
PARTITIONS = 4
SIMHASH = IndexParams(algo="simhash", seed=20240601, bands=4, rows=3)
MINHASH = IndexParams(algo="minhash", seed=777, bands=4, rows=4, hashes=16, quant=100)
MIH = IndexParams(algo="mih", seed=0, segments=8)


def make_vectors(count=IMAGES, dim=DIM, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((count, dim)).astype(np.float32)


def write_feature_parquet(path, matrix, offset=10_000_000):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ids = [offset + index for index in range(matrix.shape[0])]
    table = pa.table({
        "id": pa.array(ids, pa.int64()),
        "vec": pa.array([row.tolist() for row in matrix], pa.list_(pa.float32())),
    })
    pq.write_table(table, path)
    return ids


def write_phash_parquet(path, codes, offset=10_000_000):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from features.phash import to_int64

    ids = [offset + index for index in range(len(codes))]
    table = pa.table({
        "id": pa.array(ids, pa.int64()),
        "h64": pa.array([to_int64(int(code)) for code in codes], pa.int64()),
    })
    pq.write_table(table, path)
    return ids


def test_config(root):
    """A Config pinned to a temporary tree, so tests never touch ~/data."""
    return Config(
        seed=20240601,
        tier="S",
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


# ---------------------------------------------------------------------------
# Pure NumPy references -- the definitions the pipeline has to match
# ---------------------------------------------------------------------------


def reference_simhash(matrix, params):
    from lsh.banding import band_keys
    from lsh.simhash import make_hyperplanes, sign_batch

    hyperplanes = make_hyperplanes(matrix.shape[1], params.bands, params.rows, params.seed)
    codes = sign_batch(matrix.astype(np.float64), hyperplanes, params.bands, params.rows)
    return band_keys(codes, params.rows)


def reference_minhash(matrix, params):
    from lsh.banding import minhash_band_keys
    from lsh.minhash import make_coefficients, minhash_signature, to_multiset_counts

    coefficients_a, coefficients_b = make_coefficients(params.hashes, params.seed)
    rows = []
    for vector in matrix:
        multiplicities = to_multiset_counts(vector, quant=params.quant)
        signature = minhash_signature(
            multiplicities, coefficients_a, coefficients_b, quant=params.quant
        )
        rows.append(minhash_band_keys(signature, params.rows))
    return rows


def reference_mih(codes, params):
    from lsh.mih import mih_keys

    return [mih_keys(int(code), segments=params.segments, bits=64) for code in codes]


def flatten(ids, key_rows):
    return {(int(key), int(image_id)) for image_id, keys in zip(ids, key_rows) for key in keys}


# ---------------------------------------------------------------------------
# Tests that need no Spark context
# ---------------------------------------------------------------------------


class ParametersTest(unittest.TestCase):
    def test_minhash_hash_count_must_match_bands_times_rows(self):
        config = test_config(Path(tempfile.gettempdir()))
        with self.assertRaises(SystemExit):
            params_from_config(config, "minhash", hashes=15, bands=4, rows=4)

    def test_index_params_rejects_inconsistent_minhash(self):
        with self.assertRaises(ValueError):
            IndexParams(algo="minhash", seed=1, bands=4, rows=4, hashes=15, quant=100)

    def test_unknown_algo_is_rejected(self):
        config = test_config(Path(tempfile.gettempdir()))
        with self.assertRaises(SystemExit):
            params_from_config(config, "hyperloglog")

    def test_seed_changes_when_geometry_changes(self):
        """Handbook 16.3: the seed is derived from the parameters, not fixed."""
        config = test_config(Path(tempfile.gettempdir()))
        narrow = params_from_config(config, "simhash", bands=4, rows=3)
        wide = params_from_config(config, "simhash", bands=8, rows=3)
        self.assertNotEqual(narrow.seed, wide.seed)
        self.assertEqual(narrow.seed, params_from_config(config, "simhash", bands=4, rows=3).seed)

    def test_params_come_from_the_config_sections(self):
        config = test_config(Path(tempfile.gettempdir()))
        params = params_from_config(config, "simhash")
        self.assertEqual((params.bands, params.rows), (4, 3))
        mih = params_from_config(config, "mih")
        self.assertEqual(mih.segments, 8)
        # one bucket key per segment, each 64/8 = 8 bits wide
        self.assertEqual(mih.describe(), {"bands": 8, "rows": 8})


class SummariseSizesTest(unittest.TestCase):
    def test_percentiles_match_numpy(self):
        sizes = np.array([1, 1, 1, 2, 25], dtype=np.int64)
        stats = summarise_sizes(sizes)
        self.assertEqual(stats["max"], 25)
        self.assertEqual(stats["mean"], 6.0)
        for field, percentile in (("p50", 50), ("p90", 90), ("p99", 99)):
            self.assertAlmostEqual(stats[field], round(float(np.percentile(sizes, percentile)), 2))

    def test_a_single_oversized_bucket_is_caught_by_max_not_p99(self):
        """One dominating bucket sits above P99 -- which is why B-3 reports max too."""
        sizes = np.concatenate([np.ones(1000, dtype=np.int64), [50_000]])
        stats = summarise_sizes(sizes)
        self.assertEqual(stats["max"], 50_000)
        self.assertEqual(stats["p99"], 1.0)

    def test_broad_skew_lifts_p99_above_the_median(self):
        """2% of buckets holding thousands of ids is the shape E8 has to treat."""
        sizes = np.concatenate([
            np.ones(980, dtype=np.int64), np.full(20, 5_000, dtype=np.int64),
        ])
        stats = summarise_sizes(sizes)
        self.assertEqual(stats["p50"], 1.0)
        self.assertGreater(stats["p99"], stats["p50"])

    def test_empty_is_rejected(self):
        with self.assertRaises(ValueError):
            summarise_sizes(np.array([], dtype=np.int64))


class BucketStatsCsvTest(unittest.TestCase):
    def test_csv_replaces_the_same_algo_and_tier(self):
        base = {field: 0 for field in BUCKET_STATS_FIELDS}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bucket_stats.csv"
            write_bucket_stats(path, dict(base, algo="simhash", tier="S", **{"max": 9}))
            write_bucket_stats(path, dict(base, algo="mih", tier="S", **{"max": 3}))
            write_bucket_stats(path, dict(base, algo="simhash", tier="S", **{"max": 5}))

            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, BUCKET_STATS_FIELDS)
                rows = list(reader)
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["algo"]: row["max"] for row in rows}, {"simhash": "5", "mih": "3"})


# ---------------------------------------------------------------------------
# The distributed path, on a real (local) Spark context
# ---------------------------------------------------------------------------


@unittest.skipUnless(PYSPARK_AVAILABLE, "需要 pyspark 才能验证分布式索引")
class LocalIndexTest(unittest.TestCase):
    """``local[P]`` with a handful of vectors must equal the NumPy path exactly."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.matrix = make_vectors()
        cls.features_path = cls.root / "white_dinov2_s.parquet"
        cls.ids = write_feature_parquet(cls.features_path, cls.matrix)

        rng = np.random.default_rng(5)
        cls.codes = [int(value) for value in rng.integers(0, 1 << 64, size=IMAGES, dtype=np.uint64)]
        cls.phash_path = cls.root / "phash_s.parquet"
        cls.phash_ids = write_phash_parquet(cls.phash_path, cls.codes)

        cls.config = test_config(cls.root)
        cls.context = create_context(cls.config, master=f"local[{PARTITIONS}]")

    @classmethod
    def tearDownClass(cls):
        cls.context.stop()
        cls._tmp.cleanup()

    def build(self, params, **kwargs):
        return build_index(self.context, self.config, params.algo, "S", params=params, **kwargs)

    # ---- simhash -----------------------------------------------------

    def test_simhash_keys_match_the_reference(self):
        result = self.build(SIMHASH, features_path=self.features_path)
        expected = flatten(self.ids, reference_simhash(self.matrix, SIMHASH))
        self.assertEqual(set(result.index.collect()), expected)
        self.assertEqual(result.stats["images"], IMAGES)
        self.assertEqual(result.stats["pairs"], IMAGES * SIMHASH.bands)

    def test_index_is_partitioned_and_complete(self):
        result = self.build(SIMHASH, features_path=self.features_path, with_stats=False)
        self.assertEqual(result.partitions, PARTITIONS)
        self.assertEqual(result.index.count(), IMAGES * SIMHASH.bands)

    def test_two_runs_produce_the_same_index(self):
        first = self.build(SIMHASH, features_path=self.features_path, with_stats=False)
        second = self.build(SIMHASH, features_path=self.features_path, with_stats=False)
        self.assertEqual(set(first.index.collect()), set(second.index.collect()))

    # ---- minhash -----------------------------------------------------

    def test_minhash_keys_match_the_reference(self):
        result = self.build(MINHASH, features_path=self.features_path)
        expected = flatten(self.ids, reference_minhash(self.matrix, MINHASH))
        self.assertEqual(set(result.index.collect()), expected)

    # ---- mih ---------------------------------------------------------

    def test_mih_keys_match_the_reference(self):
        result = self.build(MIH, phash_path=self.phash_path)
        expected = flatten(self.phash_ids, reference_mih(self.codes, MIH))
        self.assertEqual(set(result.index.collect()), expected)
        self.assertEqual(result.stats["pairs"], IMAGES * MIH.segments)

    def test_mih_reads_the_signed_int64_column_back_as_unsigned(self):
        """Bit 63 has to survive the Parquet round trip (features.phash.to_int64)."""
        extreme = [1 << 63, (1 << 64) - 1, 0, 12345]
        path = self.root / "phash_extreme.parquet"
        ids = write_phash_parquet(path, extreme, offset=20_000_000)
        result = self.build(MIH, phash_path=path)
        expected = flatten(ids, reference_mih(extreme, MIH))
        self.assertEqual(set(result.index.collect()), expected)

    # ---- statistics and output ---------------------------------------

    def test_bucket_statistics_match_the_collected_index(self):
        result = self.build(SIMHASH, features_path=self.features_path)
        sizes = np.array(sorted(Counter(key for key, _ in result.index.collect()).values()),
                         dtype=np.int64)
        stats = result.stats
        self.assertEqual(stats["buckets"], int(sizes.size))
        self.assertEqual(stats["pairs"], int(sizes.sum()))
        self.assertEqual(stats["max"], int(sizes.max()))
        for field, percentile in (("p50", 50), ("p90", 90), ("p99", 99)):
            self.assertAlmostEqual(stats[field], round(float(np.percentile(sizes, percentile)), 2))

    def test_stats_csv_is_written_with_the_contract_header(self):
        result = self.build(SIMHASH, features_path=self.features_path)
        self.assertTrue(result.stats_path.is_file())
        with result.stats_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, BUCKET_STATS_FIELDS)
            row = next(reader)
        self.assertEqual((row["algo"], row["tier"]), ("simhash", "S"))
        self.assertEqual(row["exact"], "true")

    def test_saving_the_index_round_trips_through_parquet(self):
        from pyspark.sql import SparkSession

        result = self.build(SIMHASH, features_path=self.features_path,
                            with_stats=False, save_index=True)
        self.assertTrue(result.index_path.is_dir())
        frame = SparkSession.builder.getOrCreate().read.parquet(str(result.index_path))
        reloaded = {(int(row["band_key"]), int(row["id"])) for row in frame.collect()}
        self.assertEqual(reloaded, set(result.index.collect()))


if __name__ == "__main__":
    unittest.main()
