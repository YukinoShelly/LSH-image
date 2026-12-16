"""B-5: the bucket self-join, the three skew policies, and the two verifiers.

Two layers, for the same reason as B-3/B-4:

* the **policy semantics** are pure Python and are tested against a plain
  reference on buckets small enough to check by hand -- the whole point of
  ``truncate`` and ``split`` is which pairs they drop, and that has to be exact;
* the **distributed path** runs on ``local[P]`` and must reproduce the same pair
  sets, because the accumulators that report "how many buckets we threw away" are
  only trustworthy if the pairs they describe are the pairs Spark actually emits.

The MinHash skew on the S tier (a 3,712-image bucket) is not a bug in the join:
unrelated image pairs there have a generalized Jaccard of ~0.17, so ``J**r`` with
``r=4`` predicts ~25 bucket mates per image per band against a measured mean of
28.8.  What belongs to B-5 is that the three policies behave exactly as handbook
8.7 specifies.
"""

import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import Config
from pipeline.build_index import IndexParams, build_index
from pipeline.near_dup import (
    EDGE_FIELDS,
    MODES,
    SKEW_STATS_FIELDS,
    SkewPolicy,
    bucket_pairs,
    fold_codes,
    new_stats,
    pair_count,
    self_join,
    signature_fold,
    stats_values,
    verify_cosine,
    verify_hamming,
    write_edges,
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


class FakeAccumulator:
    """Stands in for ``context.accumulator(0)`` -- only ``+=`` and ``.value``."""

    def __init__(self, value=0):
        self.value = value

    def __iadd__(self, other):
        self.value += other
        return self


# ---------------------------------------------------------------------------
# Policy semantics (no Spark)
# ---------------------------------------------------------------------------


class PairCountTest(unittest.TestCase):
    def test_counts_unordered_pairs(self):
        self.assertEqual(pair_count(0), 0)
        self.assertEqual(pair_count(1), 0)
        self.assertEqual(pair_count(2), 1)
        self.assertEqual(pair_count(4), 6)
        self.assertEqual(pair_count(3712), 3712 * 3711 // 2)


class SkewPolicyTest(unittest.TestCase):
    def test_the_three_modes_are_the_handbook_s_three(self):
        self.assertEqual(MODES, ("none", "truncate", "split"))

    def test_rejects_an_unknown_mode(self):
        with self.assertRaises(ValueError):
            SkewPolicy(mode="sample")

    def test_cap_below_two_is_refused_outside_none(self):
        with self.assertRaises(ValueError):
            SkewPolicy(mode="truncate", cap=1)
        SkewPolicy(mode="none", cap=1)                    # cap is irrelevant here

    def test_sub_bits_is_bounded(self):
        with self.assertRaises(ValueError):
            SkewPolicy(mode="split", sub_bits=0)
        with self.assertRaises(ValueError):
            SkewPolicy(mode="split", sub_bits=17)

    def test_tags_name_the_files(self):
        self.assertEqual(SkewPolicy(mode="none").tag, "none")
        self.assertEqual(SkewPolicy(mode="truncate", cap=500).tag, "truncate500")
        self.assertEqual(SkewPolicy(mode="split", cap=200, sub_bits=4).tag, "split200x4")


class BucketPairsTest(unittest.TestCase):
    def test_none_emits_every_pair_in_canonical_order(self):
        pairs = list(bucket_pairs([9, 3, 1, 5], SkewPolicy(mode="none")))
        self.assertEqual(pairs, [(1, 3), (1, 5), (1, 9), (3, 5), (3, 9), (5, 9)])

    def test_a_lone_image_produces_nothing(self):
        self.assertEqual(list(bucket_pairs([7], SkewPolicy(mode="none"))), [])
        self.assertEqual(list(bucket_pairs([], SkewPolicy(mode="none"))), [])

    def test_order_comes_from_the_ids_not_from_the_input(self):
        forward = list(bucket_pairs([1, 2, 3], SkewPolicy(mode="none")))
        backward = list(bucket_pairs([3, 2, 1], SkewPolicy(mode="none")))
        self.assertEqual(forward, backward, "groupByKey 的到达顺序不能影响输出")

    def test_truncate_drops_the_whole_bucket(self):
        """Handbook 8.7: a bucket over M yields no pairs at all."""
        stats = new_stats()
        pairs = list(bucket_pairs([9, 3, 1, 5], SkewPolicy(mode="truncate", cap=3), stats=stats))
        self.assertEqual(pairs, [])
        self.assertEqual(stats["truncated_buckets"], 1)
        self.assertEqual(stats["truncated_images"], 4)
        self.assertEqual(stats["dropped_pairs"], 6)

    def test_truncate_keeps_a_bucket_sitting_exactly_on_the_cap(self):
        stats = new_stats()
        pairs = list(bucket_pairs([9, 3, 1, 5], SkewPolicy(mode="truncate", cap=4), stats=stats))
        self.assertEqual(len(pairs), 6)
        self.assertEqual(stats["truncated_buckets"], 0)

    def test_split_re_buckets_instead_of_dropping(self):
        stats = new_stats()
        sub_keys = {1: 0, 3: 0, 5: 1, 9: 1}               # & 1 -> 0, 0, 1, 1
        pairs = list(bucket_pairs([9, 3, 1, 5], SkewPolicy(mode="split", cap=3, sub_bits=1),
                                  sub_keys=sub_keys, stats=stats))
        self.assertEqual(pairs, [(1, 3), (5, 9)])
        self.assertEqual(stats["split_buckets"], 1)
        self.assertEqual(stats["split_sub_buckets"], 2)
        self.assertEqual(stats["split_pairs"], 2)
        self.assertEqual(stats["truncated_buckets"], 0)

    def test_split_keeps_everything_when_the_fold_agrees(self):
        sub_keys = {1: 2, 3: 2, 5: 2, 9: 2}
        pairs = list(bucket_pairs([9, 3, 1, 5], SkewPolicy(mode="split", cap=3, sub_bits=4),
                                  sub_keys=sub_keys))
        self.assertEqual(len(pairs), 6)

    def test_split_is_a_strict_subset_of_none(self):
        """Subdivision may only remove pairs; it can never invent one."""
        ids = list(range(12))
        rng = np.random.default_rng(3)
        sub_keys = {value: int(rng.integers(0, 1 << 40)) for value in ids}
        everything = set(bucket_pairs(ids, SkewPolicy(mode="none")))
        subdivided = set(bucket_pairs(ids, SkewPolicy(mode="split", cap=4, sub_bits=2),
                                      sub_keys=sub_keys))
        self.assertTrue(subdivided <= everything)

    def test_split_requires_the_fold(self):
        with self.assertRaises(ValueError):
            list(bucket_pairs([1, 2, 3, 4, 5], SkewPolicy(mode="split", cap=3)))

    def test_split_leaves_small_buckets_alone(self):
        stats = new_stats()
        pairs = list(bucket_pairs([1, 2, 3], SkewPolicy(mode="split", cap=10, sub_bits=4),
                                  sub_keys={1: 0, 2: 1, 3: 1}, stats=stats))
        self.assertEqual(len(pairs), 3)
        self.assertEqual(stats["split_buckets"], 0)


class StatsTest(unittest.TestCase):
    def test_new_stats_covers_every_counter(self):
        self.assertEqual(sorted(new_stats()), sorted(SKEW_STATS_FIELDS))

    def test_stats_values_unwraps_accumulators(self):
        accumulators = {name: FakeAccumulator(index) for index, name in
                        enumerate(SKEW_STATS_FIELDS)}
        values = stats_values(accumulators)
        self.assertEqual(list(values), SKEW_STATS_FIELDS)
        self.assertTrue(all(isinstance(value, int) for value in values.values()))

    def test_stats_values_handles_none(self):
        self.assertEqual(stats_values(None), {name: 0 for name in SKEW_STATS_FIELDS})

    def test_a_bucket_can_increment_an_accumulator_in_place(self):
        stats = {name: FakeAccumulator(0) for name in SKEW_STATS_FIELDS}
        list(bucket_pairs([1, 2, 3], SkewPolicy(mode="truncate", cap=2), stats=stats))
        self.assertEqual(stats["truncated_buckets"].value, 1)


class FoldCodesTest(unittest.TestCase):
    def test_is_deterministic(self):
        codes = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
        np.testing.assert_array_equal(fold_codes(codes), fold_codes(codes))

    def test_identical_rows_fold_identically(self):
        codes = np.array([[7, -9], [1, 1], [7, -9]], dtype=np.int64)
        folded = fold_codes(codes)
        self.assertEqual(folded[0], folded[2])
        self.assertNotEqual(folded[0], folded[1])

    def test_handles_the_sign_bit(self):
        """Feature-derived codes can be negative; a fold must not choke on them."""
        codes = np.array([[-1, -1], [0, 0], [1, 1]], dtype=np.int64)
        folded = fold_codes(codes)
        self.assertEqual(folded.dtype, np.dtype(np.uint64))
        self.assertNotEqual(folded[0], folded[1])

    def test_one_dimensional_input_is_treated_as_one_column(self):
        self.assertEqual(int(fold_codes(np.array([5], dtype=np.int64))[0]),
                         int(fold_codes(np.array([[5]], dtype=np.int64))[0]))


# ---------------------------------------------------------------------------
# Distributed path
# ---------------------------------------------------------------------------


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


def reference_buckets(index_pairs):
    buckets = defaultdict(list)
    for key, image_id in index_pairs:
        buckets[int(key)].append(int(image_id))
    return buckets


def reference_pairs(buckets, policy, sub_keys=None):
    out = set()
    for members in buckets.values():
        ids = sorted(members)
        if len(ids) < 2:
            continue
        if policy.mode == "truncate" and len(ids) > policy.cap:
            continue
        if policy.mode == "split" and len(ids) > policy.cap:
            groups = defaultdict(list)
            for image_id in ids:
                groups[int(sub_keys[image_id]) & policy.sub_mask].append(image_id)
            for group in groups.values():
                for i in range(len(group)):
                    for j in range(i + 1, len(group)):
                        out.add((group[i], group[j]))
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                out.add((ids[i], ids[j]))
    return out


@unittest.skipUnless(PYSPARK_AVAILABLE, "需要 pyspark 才能验证分布式自连接")
class LocalNearDupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.matrix = make_vectors()
        cls.features_path = cls.root / "white_dinov2_s.parquet"
        cls.ids = write_feature_parquet(cls.features_path, cls.matrix)
        cls.config = Config(
            seed=20240601, tier="S",
            tiers={"S": ["holidays"], "M": ["holidays"], "L": ["holidays"]},
            paths={
                "data_root": cls.root / "data",
                "results_root": cls.root / "results",
                "features_dir": cls.root / "data" / "features",
                "figures_dir": cls.root / "figures",
            },
            feature={"model": "dinov2", "whiten_dim": 256},
            simhash={"bands": 4, "rows": 3, "multiprobe_m": 1, "family": "simhash"},
            minhash={"hashes": 16, "bands": 4, "rows": 4, "quant": 100, "family": "minhash"},
            mih={"segments": 8},
            index={"partitions": PARTITIONS, "bucket_cap": 0, "cache": True},
            query={"topk": 100, "chunk": 8},
        )
        cls.context = create_context(cls.config, master=f"local[{PARTITIONS}]")
        cls.index_result = build_index(
            cls.context, cls.config, "simhash", "S", params=SIMHASH,
            features_path=cls.features_path, with_stats=False,
        )
        cls.index = cls.index_result.index
        cls.buckets = reference_buckets(cls.index.collect())
        cls.largest = max(len(members) for members in cls.buckets.values())

    @classmethod
    def tearDownClass(cls):
        cls.context.stop()
        cls._tmp.cleanup()

    def join(self, policy, **kwargs):
        return self_join(self.index, policy, partitions=PARTITIONS, **kwargs)

    def test_self_join_reuses_the_index_partitioner(self):
        """The precondition for 'no extra shuffle': both sides ask for the same one.

        PySpark hands back a ``Partitioner`` proxy, so the class cannot be named
        directly.  Counting ``ShuffledRDD`` in the debug string is the honest
        check instead: Spark reuses a partitioning only when
        ``self.partitioner == Some(HashPartitioner(P))``, and when it does the
        ``groupByKey`` degenerates to a ``mapPartitions`` with no new shuffle.
        """
        self.assertEqual(self.index.getNumPartitions(), PARTITIONS)
        self.assertEqual(self.index.groupByKey(PARTITIONS).getNumPartitions(), PARTITIONS)
        before = self.index.toDebugString().decode().count("ShuffledRDD")
        after = self.index.groupByKey(PARTITIONS).toDebugString().decode().count("ShuffledRDD")
        self.assertEqual(after, before, "groupByKey 不应在已分区的索引上再引入一次 Shuffle")

    def test_none_matches_the_reference(self):
        policy = SkewPolicy(mode="none")
        got = set(self.join(policy).collect())
        self.assertEqual(got, reference_pairs(self.buckets, policy))

    def test_truncate_matches_the_reference(self):
        policy = SkewPolicy(mode="truncate", cap=max(self.largest - 1, 2))
        stats = {name: self.context.accumulator(0) for name in SKEW_STATS_FIELDS}
        got = set(self.join(policy, stats=stats).collect())
        self.assertEqual(got, reference_pairs(self.buckets, policy))
        oversized = [len(m) for m in self.buckets.values() if len(m) > policy.cap]
        self.assertEqual(stats["truncated_buckets"].value, len(oversized))
        self.assertEqual(stats["truncated_images"].value, sum(oversized))
        self.assertEqual(stats["dropped_pairs"].value,
                         sum(pair_count(size) for size in oversized))

    def test_cap_drops_only_the_oversized_buckets(self):
        """A hand-built index, so the boundary is visible: cap=2 drops the 3-image bucket."""
        keyed = self.context.parallelize(
            [(0, 1), (0, 2), (0, 3), (1, 10), (1, 11)], 2)
        got = set(self_join(keyed, SkewPolicy(mode="truncate", cap=2), partitions=2).collect())
        self.assertEqual(got, {(10, 11)})
        kept = set(self_join(keyed, SkewPolicy(mode="none"), partitions=2).collect())
        self.assertEqual(len(kept), 4, "不治理时两个桶分别贡献 3 对和 1 对")

    def test_split_matches_the_reference(self):
        policy = SkewPolicy(mode="split", cap=max(self.largest - 1, 2), sub_bits=2)
        fold = dict(signature_fold(
            self.context.parallelize(list(zip(self.ids, [row for row in self.matrix])), PARTITIONS),
            SIMHASH,
        ).collect())
        broadcast = self.context.broadcast(fold)
        stats = {name: self.context.accumulator(0) for name in SKEW_STATS_FIELDS}
        got = set(self.join(policy, sub_keys=broadcast, stats=stats).collect())
        self.assertEqual(got, reference_pairs(self.buckets, policy, sub_keys=fold))
        self.assertEqual(stats["truncated_buckets"].value, 0,
                         "细分模式不该报告截断")

    def test_signature_fold_is_stable_across_partitionings(self):
        pairs = list(zip(self.ids, [row for row in self.matrix]))
        one = dict(signature_fold(self.context.parallelize(pairs, 1), SIMHASH).collect())
        many = dict(signature_fold(self.context.parallelize(pairs, PARTITIONS), SIMHASH).collect())
        self.assertEqual(one, many)

    def test_verify_cosine_matches_numpy(self):
        policy = SkewPolicy(mode="none")
        pairs = self.join(policy)
        normalised = self.matrix / np.linalg.norm(self.matrix, axis=1, keepdims=True)
        db_ids = np.asarray(self.ids, dtype=np.int64)
        got = {(a, b, round(score, 6))
               for a, b, score, distance in verify_cosine(pairs, db_ids, normalised, 0.5).collect()}
        expected = set()
        row_of = {image_id: row for row, image_id in enumerate(self.ids)}
        for a, b in reference_pairs(self.buckets, policy):
            score = float(normalised[row_of[a]] @ normalised[row_of[b]])
            if score >= 0.5:
                expected.add((a, b, round(score, 6)))
        self.assertEqual(got, expected)

    def test_verify_cosine_leaves_distance_null(self):
        pairs = self.join(SkewPolicy(mode="none"))
        normalised = self.matrix / np.linalg.norm(self.matrix, axis=1, keepdims=True)
        edges = verify_cosine(pairs, np.asarray(self.ids, dtype=np.int64), normalised, -1.0)
        distances = {distance for _, _, _, distance in edges.collect()}
        self.assertEqual(distances, {None})

    def test_verify_hamming_matches_numpy(self):
        rng = np.random.default_rng(11)
        codes = rng.integers(0, 1 << 64, size=IMAGES, dtype=np.uint64)
        base = codes[0]
        codes[1] = base ^ np.uint64(0b1111)                # distance 4
        codes[2] = base ^ np.uint64(0b1111)                # distance 0 from codes[1]
        pairs = self.context.parallelize(
            [(int(self.ids[0]), int(self.ids[1])),
             (int(self.ids[0]), int(self.ids[2])),
             (int(self.ids[1]), int(self.ids[2]))], 2)
        edges = verify_hamming(pairs, np.asarray(self.ids, dtype=np.int64), codes, 3).collect()
        self.assertEqual({(a, b, d) for a, b, _, d in edges},
                         {(int(self.ids[1]), int(self.ids[2]), 0)})
        for _, _, score, distance in edges:
            self.assertAlmostEqual(score, 1.0 - distance / 64.0)

    def test_edges_parquet_carries_the_contract_columns(self):
        import pyarrow.parquet as pq

        pairs = self.join(SkewPolicy(mode="none"))
        normalised = self.matrix / np.linalg.norm(self.matrix, axis=1, keepdims=True)
        # tau below -1 keeps everything: random 8-d vectors have cosine spread
        # over [-1, 1], so a tau of 0 would silently halve the expected set.
        edges = verify_cosine(pairs, np.asarray(self.ids, dtype=np.int64), normalised, -2.0)
        path = self.root / "edges_simhash_s.parquet"
        write_edges(edges, path)
        table = pq.read_table(path)
        self.assertEqual(table.column_names, EDGE_FIELDS)
        self.assertEqual(table.num_rows, len(reference_pairs(self.buckets,
                                                            SkewPolicy(mode="none"))))
        self.assertEqual(table.column("distance").null_count, table.num_rows,
                         "余弦校验没有汉明距离，该列应为 null 而不是 0")


if __name__ == "__main__":
    unittest.main()
