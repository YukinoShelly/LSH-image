"""Near-duplicate self-join and skew control -- task B-5 of handbook v3.0 section 14.

Contract of B-5:

    ==========  =====================================================================
    输出        候选对、校验后的边 ``results/edges_<algo>_<tier>.parquet``；
                被截断桶数与涉及图片数（累加器）
    要求        支持“不处理 / 截断 M / 自适应细分”三种模式；校验支持余弦 ≥ τ 与
                汉明 ≤ d
    ==========  =====================================================================

Three modes, and why the third one exists
-----------------------------------------
``none``
    Every bucket contributes all ``C(n, 2)`` pairs.  This is the ground truth for
    recall but it is also the thing that blows up: B-3 measured a MinHash bucket
    holding **3,712** images on the S tier, which is 6.9 M pairs from a single
    group.
``truncate``
    Handbook 8.7's own pseudocode: a bucket larger than ``M`` yields **no** pairs
    at all, and the accumulator records how many buckets and how many images were
    lost.  Dropping beats keeping a prefix: ids are arbitrary integers, so
    ``ids[:M]`` would keep an arbitrary subset of the bucket and report a recall
    that depends on the id numbering rather than on similarity.
``split``
    Adaptive subdivision -- a bucket larger than ``M`` is re-bucketed by ``r'``
    further signature bits and only the sub-buckets contribute pairs.  Unlike
    truncation this keeps most of the pairs alphabet a big bucket contains, at the
    cost of the pairs that land in different sub-buckets.  Because the sub-bucket
    is derived from the image's own signature, the pairs it drops are the least
    similar ones in the bucket rather than an arbitrary slice.

Where the ``r'`` bits come from
-------------------------------
The band key alone does not carry them: ``(b << r) | code`` is all ``B-3``
publishes, and re-deriving a second band would mean recomputing the signature
per image anyway.  Instead each image gets one extra **64-bit fold of its full
signature** (:func:`signature_fold`), computed in a single extra pass over the
source that involves no shuffle.  Two images in the same band already agree on
the ``r`` bits of that band, so their folds differ essentially at random and
splitting on ``fold & 2**r' `` divides an oversized bucket into ``2**r'``
roughly equal parts -- the same behaviour as spending ``r'`` additional
signature bits, without a family-specific second-bit reader for each of SimHash,
MinHash and MIH.  The fold map is collected to the driver (one uint64 per image:
256 KB for the S tier) and broadcast; it is only ever built when ``mode='split'``.

Shuffles this costs
-------------------
``partition_index`` gives ``(band_key, id)`` a ``HashPartitioner(P)``, and
``groupByKey(P)`` asks for exactly that partitioner, so the self-join adds **no
shuffle at all** for ``none`` and ``truncate`` -- the index shuffle from B-3 is
reused.  ``split`` adds the fold pass (a map, no shuffle) and the broadcast.
That is the honest cost story E8 needs: skew control is not bought with extra
shuffles, it is bought with recall.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping
import argparse
import json
import time

import numpy as np

from common.config import Config, load_config
from pipeline.build_index import (
    ALGOS,
    BATCH_SIZE,
    IndexParams,
    IndexResult,
    build_index,
    params_from_config,
    read_feature_rdd,
    read_phash_rdd,
)

__all__ = [
    "CANDIDATE_FIELDS",
    "DESCRIPTION",
    "EDGE_FIELDS",
    "MODES",
    "SKEW_STATS_FIELDS",
    "VERIFY_BATCH",
    "SkewPolicy",
    "JoinResult",
    "bucket_pairs",
    "default_threshold",
    "default_verifier",
    "fold_codes",
    "near_dup",
    "new_stats",
    "pair_count",
    "self_join",
    "signature_fold",
    "stats_values",
    "verify_cosine",
    "verify_hamming",
    "write_candidates",
    "write_edges",
]

DESCRIPTION = "近重复自连接与倾斜治理（契约 B-5）"

#: Handbook 8.7's three policies.  ``none`` is the ungoverned baseline that E8
#: measures the other two against.
MODES = ("none", "truncate", "split")

#: Verified edges.  ``score`` is cosine for SimHash/MinHash and ``1 - d/64`` for
#: MIH; ``distance`` is the Hamming distance and stays **null** for the cosine
#: verifier rather than being faked with a 0 (contract 16.5's rule: a field that
#: does not apply is left empty, not filled with zero).
EDGE_FIELDS = ["id_a", "id_b", "score", "distance"]

CANDIDATE_FIELDS = ["id_a", "id_b"]

#: Counters the accumulators collect, in report order.
SKEW_STATS_FIELDS = [
    "buckets",
    "truncated_buckets",
    "truncated_images",
    "dropped_pairs",
    "split_buckets",
    "split_sub_buckets",
    "split_pairs",
]

#: 64-bit fold constants (splitmix64-style; any odd 64-bit constants work).
_FOLD_SEED = np.uint64(0x9E3779B97F4A7C15)
_FOLD_MUL = np.uint64(0xBF58476D1CE4E5B9)
_FOLD_MIX = np.uint64(0x94D049BB133111EB)
_FOLD_SHIFT = np.uint64(31)
MASK64 = (1 << 64) - 1

#: Pairs scored per NumPy call inside the verifiers.  See :func:`verify_cosine`.
VERIFY_BATCH = 200_000


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkewPolicy:
    """How to handle buckets that are too large.

    ``cap`` is the ``M`` of handbook 8.7; it only bites when ``mode`` is not
    ``none``.  ``sub_bits`` is the ``r'`` of the adaptive-subdivision mode.
    """

    mode: str = "truncate"
    cap: int = 500
    sub_bits: int = 4

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}, expected one of {MODES}")
        if self.mode != "none" and self.cap < 2:
            raise ValueError(f"cap={self.cap} would also drop pairs of 2-image buckets")
        if self.mode == "split" and not 1 <= self.sub_bits <= 16:
            raise ValueError(f"sub_bits={self.sub_bits} must be within 1..16")

    @property
    def sub_mask(self) -> int:
        return (1 << self.sub_bits) - 1

    @property
    def tag(self) -> str:
        """Stable suffix for file names: ``none``, ``truncate500``, ``split500x4``."""
        if self.mode == "none":
            return "none"
        if self.mode == "truncate":
            return f"truncate{self.cap}"
        return f"split{self.cap}x{self.sub_bits}"

    def describe(self) -> dict:
        return {"mode": self.mode, "cap": self.cap,
                "sub_bits": self.sub_bits if self.mode == "split" else 0}


# ---------------------------------------------------------------------------
# The bucket self-join (pure Python; Spark feeds it through mapPartitions)
# ---------------------------------------------------------------------------


def pair_count(size: int) -> int:
    """``C(size, 2)`` -- how many distinct pairs a bucket of ``size`` implies."""
    return size * (size - 1) // 2


def new_stats() -> dict[str, int]:
    """Zeroed counters.  Spark swaps these for ``context.accumulator(0)``."""
    return {name: 0 for name in SKEW_STATS_FIELDS}


def stats_values(stats: Mapping[str, Any] | None) -> dict[str, int]:
    """Read the counters, unwrapping Spark accumulators with ``.value``."""
    if not stats:
        return {name: 0 for name in SKEW_STATS_FIELDS}
    values = {}
    for name in SKEW_STATS_FIELDS:
        entry = stats.get(name, 0)
        values[name] = int(getattr(entry, "value", entry))
    return values


def _emit_bucket(ids: list[int]) -> Iterator[tuple[int, int]]:
    for i in range(len(ids)):
        left = ids[i]
        for j in range(i + 1, len(ids)):
            yield left, ids[j]


def bucket_pairs(ids: Iterable, policy: SkewPolicy,
                 sub_keys: Mapping[int, int] | None = None,
                 stats: dict | None = None) -> Iterator[tuple[int, int]]:
    """Yield the canonical ``(smaller_id, larger_id)`` pairs of one bucket.

    ``stats`` is mutated in place; it may be a plain dict or a dict of Spark
    accumulators, both of which support ``stats[key] += value``.

    The ids are sorted first so the emitted pair set does not depend on the order
    ``groupByKey`` happened to hand them over, and so that a rerun on the same
    input produces the same pairs in the same order.
    """
    ordered = sorted(int(value) for value in ids)
    size = len(ordered)
    if size < 2:
        return

    if stats is not None:
        stats["buckets"] += 1

    if policy.mode == "truncate" and size > policy.cap:
        if stats is not None:
            stats["truncated_buckets"] += 1
            stats["truncated_images"] += size
            stats["dropped_pairs"] += pair_count(size)
        return

    if policy.mode == "split" and size > policy.cap:
        if sub_keys is None:
            raise ValueError("mode='split' needs sub_keys (the signature fold)")
        groups: dict[int, list[int]] = {}
        for image_id in ordered:
            groups.setdefault(int(sub_keys[image_id]) & policy.sub_mask, []).append(image_id)
        if stats is not None:
            stats["split_buckets"] += 1
            stats["split_sub_buckets"] += len(groups)
        kept = 0
        for members in groups.values():
            for pair in _emit_bucket(members):
                kept += 1
                yield pair
        if stats is not None:
            stats["split_pairs"] += kept
        return

    for pair in _emit_bucket(ordered):
        yield pair


def self_join(key_rdd, policy: SkewPolicy, *, sub_keys=None, partitions: int | None = None,
              stats: dict | None = None, distinct: bool = True):
    """``RDD[(band_key, id)]`` -> ``RDD[(id_a, id_b)]`` (canonical order).

    ``partitions`` should be the partition count B-3 already gave the index: with
    matching ``HashPartitioner``s Spark reuses the existing partitioning and the
    ``groupByKey`` moves no data.  Passing ``None`` lets Spark pick, which costs a
    full re-shuffle of the index.

    ``distinct=True`` is handbook 8.7's order -- dedup the candidate pairs, then
    verify.  It costs a shuffle over every candidate pair, and on the S tier that
    is 254 M pairs for MinHash, which is exactly the bill the skew policies exist
    to avoid.  ``distinct=False`` leaves duplicates in and lets the caller dedup
    after verification instead, when only the surviving edges need to move.
    """
    grouped = (key_rdd.groupByKey(partitions) if partitions else key_rdd.groupByKey())

    def emit(items: Iterator) -> Iterator[tuple[int, int]]:
        mapping = None if sub_keys is None else sub_keys.value
        for _band_key, members in items:
            yield from bucket_pairs(members, policy, mapping, stats)

    joined = grouped.mapPartitions(emit)
    return joined.distinct() if distinct else joined


# ---------------------------------------------------------------------------
# The `split` mode's extra bits
# ---------------------------------------------------------------------------


def fold_codes(codes: np.ndarray) -> np.ndarray:
    """Fold an ``int64[n, k]`` signature matrix into one ``uint64`` per row.

    Deterministic by construction (fixed constants, wrap-around arithmetic), which
    matters because the fold decides which sub-bucket an image lands in: a fold
    that changed between runs would change the edges.
    """
    matrix = np.asarray(codes)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    unsigned = matrix.astype(np.int64).astype(np.uint64)
    accumulator = np.full(unsigned.shape[0], _FOLD_SEED, dtype=np.uint64)
    for column in range(unsigned.shape[1]):
        accumulator ^= unsigned[:, column] * _FOLD_MUL
        accumulator *= _FOLD_MIX
        accumulator ^= accumulator >> _FOLD_SHIFT
    return accumulator


def _fold_partition(items: Iterable, params: IndexParams, hyperplanes, coefficients,
                    batch_size: int) -> Iterator[tuple[int, np.uint64]]:
    from lsh.minhash import minhash_signature, to_multiset_counts
    from lsh.simhash import sign_batch

    ids: list[int] = []
    vectors: list[np.ndarray] = []

    def emit() -> Iterator[tuple[int, np.uint64]]:
        if not ids:
            return
        if params.algo == "simhash":
            codes = sign_batch(np.asarray(vectors, dtype=np.float64), hyperplanes,
                               params.bands, params.rows)
            folded = fold_codes(codes)
        else:
            rows = []
            for vector in vectors:
                counts = to_multiset_counts(vector, quant=params.quant)
                signature = minhash_signature(counts, coefficients[0], coefficients[1],
                                              quant=params.quant)
                rows.append(signature)
            folded = fold_codes(np.asarray(rows, dtype=np.int64))
        for position, image_id in enumerate(ids):
            yield int(image_id), np.uint64(folded[position])
        ids.clear()
        vectors.clear()

    for image_id, vector in items:
        ids.append(int(image_id))
        vectors.append(np.asarray(vector, dtype=np.float64))
        if len(ids) >= batch_size:
            yield from emit()
    yield from emit()


def signature_fold(source, params: IndexParams, batch_size: int = BATCH_SIZE):
    """``RDD[(id, vec|h64)]`` -> ``RDD[(id, uint64 fold of the full signature)]``.

    One extra pass over the source with **no shuffle**.  MIH needs no work at all:
    its input *is* the 64-bit code the fold is meant to summarise.
    """
    if params.algo == "mih":
        return source.map(
            lambda item: (int(item[0]), np.uint64(int(item[1]) & MASK64))
        )

    if params.algo == "simhash":
        from lsh.simhash import make_hyperplanes

        sample = source.take(1)
        if not sample:
            raise SystemExit("特征为空，无法计算签名折值")
        dim = int(np.asarray(sample[0][1]).size)
        hyperplanes = make_hyperplanes(dim, params.bands, params.rows, params.seed)
        broadcast = source.context.broadcast(hyperplanes)
        return source.mapPartitions(
            lambda items: _fold_partition(items, params, broadcast.value, None, batch_size)
        )

    from lsh.minhash import make_coefficients

    coefficients_a, coefficients_b = make_coefficients(params.hashes, params.seed)
    broadcast_a = source.context.broadcast(coefficients_a)
    broadcast_b = source.context.broadcast(coefficients_b)
    return source.mapPartitions(
        lambda items: _fold_partition(
            items, params, None, (broadcast_a.value, broadcast_b.value), batch_size
        )
    )


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _database(context, config: Config, tier: str, algo: str,
              features_path=None, phash_path=None):
    from pipeline.query_batch import load_database

    return load_database(context, config, tier, algo,
                         features_path=features_path, phash_path=phash_path)


def verify_cosine(pairs, db_ids, db_matrix, tau: float,
                  batch_size: int = VERIFY_BATCH):
    """Keep pairs whose cosine is ``>= tau``; emit ``(id_a, id_b, score, None)``.

    The library vectors are already L2-normalised by :func:`load_database`, so the
    dot product is the cosine.  The whole matrix is broadcast, exactly as B-4's
    broadcast rerank does: 32k x 256 float32 is 33 MB on the S tier.

    Pairs are scored in batches rather than gathered per partition: the ungoverned
    MinHash self-join produces 254 M pairs (measured, S tier), which is 32 M per
    partition -- collecting one partition's worth into Python lists first would
    exhaust the executor before a single dot product ran.
    """
    id_to_row = {int(image_id): row for row, image_id in enumerate(db_ids)}
    row_to_id = np.asarray(db_ids, dtype=np.int64)
    broadcast_rows = pairs.context.broadcast(id_to_row)
    broadcast_matrix = pairs.context.broadcast(np.asarray(db_matrix, dtype=np.float32))
    floor = float(tau)

    def partition(items: Iterator) -> Iterator[tuple[int, int, float, None]]:
        rows = broadcast_rows.value
        matrix = broadcast_matrix.value
        left: list[int] = []
        right: list[int] = []

        def flush() -> Iterator[tuple[int, int, float, None]]:
            if not left:
                return
            indices_a = np.asarray(left, dtype=np.int64)
            indices_b = np.asarray(right, dtype=np.int64)
            scores = np.einsum("ij,ij->i", matrix[indices_a], matrix[indices_b])
            for position in np.nonzero(scores >= floor)[0].tolist():
                yield (int(row_to_id[indices_a[position]]),
                       int(row_to_id[indices_b[position]]),
                       float(scores[position]), None)
            left.clear()
            right.clear()

        for id_a, id_b in items:
            row_a = rows.get(int(id_a))
            row_b = rows.get(int(id_b))
            if row_a is None or row_b is None:
                continue
            left.append(row_a)
            right.append(row_b)
            if len(left) >= batch_size:
                yield from flush()
        yield from flush()

    return pairs.mapPartitions(partition)


def verify_hamming(pairs, db_ids, db_codes, max_distance: int,
                   batch_size: int = VERIFY_BATCH):
    """Keep pairs with ``d_H <= max_distance``; emit ``(id_a, id_b, 1-d/64, d)``."""
    id_to_row = {int(image_id): row for row, image_id in enumerate(db_ids)}
    row_to_id = np.asarray(db_ids, dtype=np.int64)
    broadcast_rows = pairs.context.broadcast(id_to_row)
    broadcast_codes = pairs.context.broadcast(np.asarray(db_codes, dtype=np.uint64))
    ceiling = int(max_distance)

    def partition(items: Iterator) -> Iterator[tuple[int, int, float, int]]:
        rows = broadcast_rows.value
        codes = broadcast_codes.value
        left: list[int] = []
        right: list[int] = []

        def flush() -> Iterator[tuple[int, int, float, int]]:
            if not left:
                return
            indices_a = np.asarray(left, dtype=np.int64)
            indices_b = np.asarray(right, dtype=np.int64)
            distances = np.bitwise_count(codes[indices_a] ^ codes[indices_b])
            for position in np.nonzero(distances <= ceiling)[0].tolist():
                distance = int(distances[position])
                yield (int(row_to_id[indices_a[position]]),
                       int(row_to_id[indices_b[position]]),
                       float(1.0 - distance / 64.0), distance)
            left.clear()
            right.clear()

        for id_a, id_b in items:
            row_a = rows.get(int(id_a))
            row_b = rows.get(int(id_b))
            if row_a is None or row_b is None:
                continue
            left.append(row_a)
            right.append(row_b)
            if len(left) >= batch_size:
                yield from flush()
        yield from flush()

    return pairs.mapPartitions(partition)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_edges(edges, path) -> Path:
    """Persist verified edges as Parquet with the contract column names.

    The frame is built straight from the RDD with an explicit schema instead of
    collecting first: the distance column is legitimately null for the cosine
    verifier, and Spark's type inference cannot type an all-null column.
    """
    from pyspark.sql import SparkSession
    from pyspark.sql.types import DoubleType, LongType, StructField, StructType

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = StructType([
        StructField("id_a", LongType(), False),
        StructField("id_b", LongType(), False),
        StructField("score", DoubleType(), False),
        StructField("distance", LongType(), True),
    ])
    rows = edges.map(
        lambda edge: (int(edge[0]), int(edge[1]), float(edge[2]),
                      None if edge[3] is None else int(edge[3]))
    )
    session = SparkSession.builder.getOrCreate()
    session.createDataFrame(rows, schema=schema).write.mode("overwrite").parquet(str(path))
    return path


def write_candidates(pairs, path) -> Path:
    """Persist the candidate pairs (before verification) as Parquet."""
    from pyspark.sql import SparkSession  # noqa: F401

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pairs.map(lambda pair: (int(pair[0]), int(pair[1]))).toDF(CANDIDATE_FIELDS)
    frame.write.mode("overwrite").parquet(str(path))
    return path


@dataclass
class JoinResult:
    """Everything one B-5 run produced, for the report and for E8."""

    algo: str
    tier: str
    policy: SkewPolicy
    verifier: str
    threshold: float
    images: int
    candidates: int
    edges: int
    stats: dict = field(default_factory=dict)
    elapsed_s: float = 0.0
    edges_path: Path | None = None
    candidates_path: Path | None = None
    report_path: Path | None = None

    def describe(self) -> dict:
        return {
            "algo": self.algo,
            "tier": self.tier,
            "policy": self.policy.describe(),
            "policy_tag": self.policy.tag,
            "verifier": self.verifier,
            "threshold": self.threshold,
            "images": self.images,
            "candidates": self.candidates,
            "edges": self.edges,
            "stats": self.stats,
            "elapsed_s": round(self.elapsed_s, 1),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def default_threshold(algo: str, verifier: str) -> float:
    """Sensible default: cosine 0.85, or a Hamming ceiling of 8 bits out of 64."""
    return 8.0 if verifier == "hamming" else 0.85


def default_verifier(algo: str) -> str:
    """MIH is the Hamming family; SimHash and MinHash are verified on cosine."""
    return "hamming" if algo == "mih" else "cosine"


def near_dup(
    context,
    config: Config | None = None,
    algo: str = "simhash",
    tier: str | None = None,
    *,
    policy: SkewPolicy | None = None,
    verifier: str | None = None,
    threshold: float | None = None,
    params: IndexParams | None = None,
    index_result: IndexResult | None = None,
    features_path=None,
    phash_path=None,
    partitions: int | None = None,
    write_candidates_to=None,
    edges_path=None,
    report_path: str | Path | None = "auto",
    batch_size: int = BATCH_SIZE,
    dedup_after_verify: bool = False,
) -> JoinResult:
    """Run the whole B-5 chain: index -> self-join -> verify -> edges.

    ``index_result`` lets a caller reuse an index it already built (E8 sweeps
    three policies over one index; rebuilding it each time would triple the run
    time and mix build cost into the skew measurement).
    """
    config = config or load_config()
    tier = (tier or config.tier).upper()
    params = params or params_from_config(config, algo)
    algo = params.algo
    policy = policy or SkewPolicy()
    verifier = verifier or default_verifier(algo)
    if verifier not in ("cosine", "hamming"):
        raise SystemExit(f"未知校验方式 {verifier!r}，可选 cosine / hamming")
    if verifier == "hamming" and algo != "mih":
        raise SystemExit("只有 mih 有 64 位汉明码可校验")
    threshold = float(threshold if threshold is not None
                      else default_threshold(algo, verifier))
    stem = f"{algo}_{tier.lower()}"

    started = time.time()
    stats = {name: context.accumulator(0) for name in SKEW_STATS_FIELDS}

    if index_result is None:
        index_result = build_index(context, config, algo, tier, params=params,
                                   features_path=features_path, phash_path=phash_path,
                                   partitions=partitions, with_stats=False)
    index = index_result.index
    images = _image_count(config, tier, index)

    sub_keys = None
    if policy.mode == "split":
        if algo == "mih":
            source = read_phash_rdd(context, _phash_path(config, tier, phash_path))
        else:
            source = read_feature_rdd(context, _features_path(config, tier, features_path))
        mapping = dict(signature_fold(source, params, batch_size=batch_size).collect())
        sub_keys = context.broadcast(mapping)

    pairs = self_join(index, policy, sub_keys=sub_keys,
                      partitions=int(index.getNumPartitions()), stats=stats,
                      distinct=not dedup_after_verify)
    # Cache before the first action on purpose.  ``pairs`` feeds three consumers
    # (the count, the verifier, the optional candidate dump) and the group stage
    # carries the accumulators: recomputing it would both triple the run time and
    # double-count the truncation statistics.
    pairs = pairs.cache()
    candidates = int(pairs.count())

    db_ids, db_values = _database(context, config, tier, algo,
                                 features_path=features_path, phash_path=phash_path)
    if verifier == "hamming":
        edges = verify_hamming(pairs, db_ids, db_values, int(threshold))
    else:
        edges = verify_cosine(pairs, db_ids, db_values, threshold)
    if dedup_after_verify:
        edges = edges.distinct()
    edges = edges.cache()
    edge_count = int(edges.count())

    if write_candidates_to is not None:
        write_candidates(pairs, write_candidates_to)
    written = None
    if edges_path is not None:
        written = write_edges(edges, edges_path)

    # Release the cached pair and edge RDDs: E8 sweeps seven policies over one
    # context, and the ungoverned baseline alone holds 23 M pairs.  Leaking them
    # would make each later policy spill for reasons that have nothing to do with
    # the policy being measured.
    edges.unpersist()
    pairs.unpersist()

    result = JoinResult(
        algo=algo, tier=tier, policy=policy, verifier=verifier, threshold=threshold,
        images=images, candidates=candidates, edges=edge_count,
        stats=stats_values(stats), elapsed_s=time.time() - started,
        edges_path=written,
        candidates_path=Path(write_candidates_to) if write_candidates_to else None,
    )

    if report_path == "auto":
        report_path = config.results_root / f"near_dup_{stem}_{policy.tag}.json"
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result.describe(), ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        result.report_path = path
    return result


def _image_count(config: Config, tier: str, index) -> int:
    """How many images the index covers.

    The tier id list is the cheap answer (a text file); counting distinct ids out
    of the index would cost a full shuffle over ``n * bands`` rows just to learn a
    number that C-2 already published.
    """
    id_file = config.tier_id_file(tier)
    if id_file.is_file():
        return int(len(np.loadtxt(id_file, dtype=np.int64).ravel()))
    return int(index.map(lambda pair: pair[1]).distinct().count())


def _features_path(config: Config, tier: str, override) -> Path:
    if override is not None:
        return Path(override)
    model = str(config.feature.get("model", "dinov2"))
    return config.features_dir / f"white_{model}_{tier.lower()}.parquet"


def _phash_path(config: Config, tier: str, override) -> Path:
    if override is not None:
        return Path(override)
    return config.features_dir / f"phash_{tier.lower()}.parquet"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--algo", default="simhash", choices=ALGOS)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--mode", default="truncate", choices=MODES)
    parser.add_argument("--cap", type=int, default=500, help="M：超过就算大桶")
    parser.add_argument("--sub-bits", type=int, default=4, help="r'：自适应细分的位数")
    parser.add_argument("--verifier", default=None, choices=("cosine", "hamming"))
    parser.add_argument("--threshold", type=float, default=None,
                        help="余弦 τ 或汉明 d，默认 cosine 0.85 / hamming 8")
    parser.add_argument("--bands", type=int, default=None)
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--hashes", type=int, default=None)
    parser.add_argument("--quant", type=int, default=None)
    parser.add_argument("--segments", type=int, default=None)
    parser.add_argument("--partitions", type=int, default=None)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--phash", type=Path, default=None)
    parser.add_argument("--write-candidates", action="store_true",
                        help="同时落盘候选对（large：S 档 MinHash 约 2000 万对）")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context

    args = parse_args(argv)
    config = load_config()
    tier = (args.tier or config.tier).upper()
    params = params_from_config(config, args.algo, bands=args.bands, rows=args.rows,
                                hashes=args.hashes, quant=args.quant,
                                segments=args.segments)
    policy = SkewPolicy(mode=args.mode, cap=args.cap, sub_bits=args.sub_bits)
    out = Path(args.out) if args.out is not None else config.results_root
    stem = f"{args.algo}_{tier.lower()}"

    print(f"=== B-5 近重复自连接：{args.algo} / {tier} / {policy.tag} ===")
    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"near-dup-{args.algo}-{tier}")
    try:
        result = near_dup(
            context, config, args.algo, tier,
            policy=policy, verifier=args.verifier, threshold=args.threshold,
            params=params, features_path=args.features, phash_path=args.phash,
            partitions=args.partitions,
            edges_path=out / f"edges_{stem}.parquet",
            write_candidates_to=(out / f"candidates_{stem}.parquet"
                                 if args.write_candidates else None),
            report_path=out / f"near_dup_{stem}_{policy.tag}.json",
        )
    finally:
        context.stop()

    print(f"  图片数      : {result.images:,}")
    print(f"  桶数        : {result.stats['buckets']:,}")
    print(f"  候选对      : {result.candidates:,}")
    print(f"  校验方式    : {result.verifier} {result.threshold}")
    print(f"  边          : {result.edges:,}")
    if result.stats["truncated_buckets"]:
        print(f"  被截断桶    : {result.stats['truncated_buckets']:,} "
              f"（涉及 {result.stats['truncated_images']:,} 张图，"
              f"丢弃 {result.stats['dropped_pairs']:,} 对）")
    if result.stats["split_buckets"]:
        print(f"  被细分桶    : {result.stats['split_buckets']:,} -> "
              f"{result.stats['split_sub_buckets']:,} 个子桶，"
              f"保留 {result.stats['split_pairs']:,} 对")
    print(f"  耗时        : {result.elapsed_s:.1f} s")
    if result.edges_path:
        print(f"  边文件      : {result.edges_path}")
    if result.report_path:
        print(f"  报告        : {result.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
