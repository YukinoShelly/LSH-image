"""Index construction -- task B-3 of handbook v3.0 section 14.

Contract of B-3:

    ========  =====================================================================
    输入      白化特征 / pHash；签名族参数（simhash / minhash / mih）
    输出      ``partitionBy(P).cache()`` 的 ``(band_key, id)`` 索引 RDD；桶大小
              分布（P50/P90/P99/max）写入 CSV；可选落盘
              ``results/index_<algo>_<tier>/``
    要求      调用 ``lsh/`` 中的函数，不复制算法代码
    ========  =====================================================================

Design notes that the other modules depend on:

* every key is a **Python ``int``**, never a string. The three families pack the
  bucket identity into one integer -- ``(b << rows) | code`` for SimHash and
  bit-sampling, ``(segment << width) | piece`` for multi-index hashing -- which
  keeps the layout stable across processes regardless of ``PYTHONHASHSEED``
  (handbook appendix B, item 1) and lets Spark range/hash-partition on it.
* :func:`build_index` returns the index already partitioned by key and cached.
  ``pipeline/query_batch.py`` (B-4) must call :func:`partition_index` with the
  **same** partition count so the join is co-partitioned; the count comes from
  ``config.index.partitions``.
* the signatures themselves are produced by ``lsh/`` and nothing here
  re-implements them: SimHash by :func:`lsh.simhash.sign_batch` +
  :func:`lsh.banding.band_keys`, MinHash by :func:`lsh.minhash.minhash_signature`
  + :func:`lsh.banding.minhash_band_keys`, MIH by :func:`lsh.mih.mih_keys`.

Bucket-size distribution: the handbook asks for P50/P90/P99/max because an
unbounded bucket is what makes the self-join in B-5 blow up. Skew is also why the
statistics report ``exact`` -- above :data:`EXACT_BUCKET_LIMIT` distinct buckets
the percentiles come from ``takeSample`` instead of a full collect, and the CSV
says so rather than pretending the numbers are exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import add
from pathlib import Path
from typing import Iterable, Iterator
import argparse
import csv
import json

import numpy as np

from common.config import Config, derive_seed, load_config

__all__ = [
    "ALGOS",
    "BUCKET_STATS_FIELDS",
    "DESCRIPTION",
    "IndexParams",
    "IndexResult",
    "bucket_statistics",
    "build_index",
    "key_pairs",
    "params_from_config",
    "partition_index",
    "read_feature_rdd",
    "read_phash_rdd",
    "summarise_sizes",
    "write_bucket_stats",
    "write_index",
]

DESCRIPTION = "建索引（契约 B-3）：三族签名 -> 分带 -> partitionBy"

#: Bucket-size distribution CSV header. ``tier`` sits in the filename only when
#: the file is per-tier, matching ``docs/路径约定.md`` §3.
BUCKET_STATS_FIELDS = [
    "algo", "tier", "bands", "rows", "images", "pairs", "buckets",
    "p50", "p90", "p99", "max", "mean", "exact",
]

#: Above this many distinct buckets the percentiles are sampled, not exact.
EXACT_BUCKET_LIMIT = 5_000_000
#: How many bucket sizes to sample when the exact path is too large.
SAMPLE_SIZE = 1_000_000
#: Vectors per ``sign_batch`` call inside a partition; keeps peak memory bounded.
BATCH_SIZE = 1024
#: pHash is 64 bits wide (handbook A-5).
PHASH_BITS = 64

ALGOS = ("simhash", "minhash", "mih")


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexParams:
    """Resolved signature parameters for one algorithm and tier."""

    algo: str
    seed: int
    bands: int = 0
    rows: int = 0
    hashes: int = 0
    quant: int = 0
    segments: int = 0

    def __post_init__(self) -> None:
        if self.algo not in ALGOS:
            raise ValueError(f"unknown algo {self.algo!r}, expected one of {ALGOS}")
        if self.algo == "mih":
            if self.segments <= 0:
                raise ValueError("mih needs segments > 0")
            return
        if self.bands <= 0 or self.rows <= 0:
            raise ValueError(f"{self.algo} needs bands > 0 and rows > 0")
        if self.algo == "minhash" and (self.hashes <= 0 or self.quant <= 0):
            raise ValueError("minhash needs hashes > 0 and quant > 0")
        if self.algo == "minhash" and self.hashes != self.bands * self.rows:
            raise ValueError(
                f"minhash hashes={self.hashes} must equal bands*rows={self.bands * self.rows}"
            )

    def describe(self) -> dict:
        """The parameter subset that belongs in a CSV row."""
        if self.algo == "mih":
            return {"bands": self.segments, "rows": PHASH_BITS // self.segments}
        return {"bands": self.bands, "rows": self.rows}


def params_from_config(
    config: Config,
    algo: str = "simhash",
    *,
    bands: int | None = None,
    rows: int | None = None,
    seed: int | None = None,
    hashes: int | None = None,
    quant: int | None = None,
    segments: int | None = None,
) -> IndexParams:
    """Resolve ``conf/config.yaml`` into :class:`IndexParams`.

    The seed is derived from ``(config.seed, 族名, 参数)`` exactly as handbook
    16.3 requires, so overriding ``bands``/``rows`` on the command line also
    changes the hyperplanes -- two different geometries can never share one
    accidental seed.
    """
    algo = str(algo).lower()
    if algo not in ALGOS:
        raise SystemExit(f"未知算法 {algo!r}，可选 {ALGOS}")

    if algo == "mih":
        chosen_segments = int(segments if segments is not None else config.mih.get("segments", 8))
        chosen_seed = int(seed) if seed is not None else derive_seed(config, "mih", chosen_segments)
        return IndexParams(algo=algo, seed=chosen_seed, segments=chosen_segments)

    if algo == "simhash":
        section = config.simhash
        chosen_bands = int(bands if bands is not None else section.get("bands", 32))
        chosen_rows = int(rows if rows is not None else section.get("rows", 8))
        chosen_seed = int(seed) if seed is not None else derive_seed(
            config, "simhash", chosen_bands, chosen_rows
        )
        return IndexParams(algo=algo, seed=chosen_seed, bands=chosen_bands, rows=chosen_rows)

    section = config.minhash
    chosen_hashes = int(hashes if hashes is not None else section.get("hashes", 128))
    chosen_bands = int(bands if bands is not None else section.get("bands", 32))
    chosen_rows = int(rows if rows is not None else section.get("rows", 4))
    chosen_quant = int(quant if quant is not None else section.get("quant", 1000))
    if chosen_hashes != chosen_bands * chosen_rows:
        raise SystemExit(
            f"minhash 的 hashes={chosen_hashes} 必须等于 bands*rows="
            f"{chosen_bands}*{chosen_rows}={chosen_bands * chosen_rows}"
        )
    chosen_seed = int(seed) if seed is not None else derive_seed(
        config, "minhash", chosen_hashes, chosen_bands, chosen_rows
    )
    return IndexParams(
        algo=algo, seed=chosen_seed, bands=chosen_bands, rows=chosen_rows,
        hashes=chosen_hashes, quant=chosen_quant,
    )


# ---------------------------------------------------------------------------
# Reading the sources (DataFrame only for Parquet IO, handbook §4.2)
# ---------------------------------------------------------------------------


def read_feature_rdd(context, path) -> "object":
    """Return ``RDD[(id, float32 vec)]`` from a contract 16.2 feature Parquet."""
    from pyspark.sql import SparkSession

    session = SparkSession.builder.getOrCreate()
    frame = session.read.parquet(str(path), columns=["id", "vec"])
    return frame.rdd.map(
        lambda row: (int(row["id"]), np.asarray(row["vec"], dtype=np.float32))
    )


def read_phash_rdd(context, path) -> "object":
    """Return ``RDD[(id, unsigned 64-bit code)]`` from ``features/phash_<tier>.parquet``.

    The column is a signed ``int64``; bit 63 therefore arrives negative and has to
    be mapped back through :func:`features.phash.from_int64` before it can be a
    valid MIH input.
    """
    from features.phash import from_int64
    from pyspark.sql import SparkSession

    session = SparkSession.builder.getOrCreate()
    frame = session.read.parquet(str(path), columns=["id", "h64"])
    return frame.rdd.map(lambda row: (int(row["id"]), from_int64(int(row["h64"]))))


# ---------------------------------------------------------------------------
# Per-partition key generation -- the only Spark-side code
# ---------------------------------------------------------------------------


def _simhash_partition(
    items: Iterable, hyperplanes, bands: int, rows: int, batch_size: int
) -> Iterator[tuple[int, int]]:
    from lsh.banding import band_keys as _band_keys
    from lsh.simhash import sign_batch

    ids: list[int] = []
    vectors: list[np.ndarray] = []

    def emit() -> Iterator[tuple[int, int]]:
        if not ids:
            return
        matrix = np.asarray(vectors, dtype=np.float64)
        codes = sign_batch(matrix, hyperplanes, bands, rows)
        keys = _band_keys(codes, rows)
        for position, image_id in enumerate(ids):
            for key in keys[position]:
                yield int(key), int(image_id)
        ids.clear()
        vectors.clear()

    for image_id, vector in items:
        ids.append(int(image_id))
        vectors.append(np.asarray(vector, dtype=np.float64))
        if len(ids) >= batch_size:
            yield from emit()
    yield from emit()


def _minhash_partition(
    items: Iterable, coefficients_a, coefficients_b, quant: int, rows: int
) -> Iterator[tuple[int, int]]:
    from lsh.banding import minhash_band_keys
    from lsh.minhash import minhash_signature, to_multiset_counts

    for image_id, vector in items:
        multiplicities = to_multiset_counts(vector, quant=quant)
        signature = minhash_signature(multiplicities, coefficients_a, coefficients_b, quant=quant)
        for key in minhash_band_keys(signature, rows):
            yield int(key), int(image_id)


def _mih_partition(items: Iterable, segments: int, bits: int) -> Iterator[tuple[int, int]]:
    from lsh.mih import mih_keys

    for image_id, code in items:
        for key in mih_keys(int(code), segments=segments, bits=bits):
            yield int(key), int(image_id)


def _feature_dim(source) -> int:
    sample = source.take(1)
    if not sample:
        raise SystemExit("特征为空，无法建索引")
    return int(np.asarray(sample[0][1]).size)


# ---------------------------------------------------------------------------
# The three families
# ---------------------------------------------------------------------------


def simhash_index(source, params: IndexParams, batch_size: int = BATCH_SIZE):
    """``RDD[(id, vec)]`` -> ``RDD[(band_key, id)]`` with SimHash banding (A-1/A-2)."""
    from lsh.simhash import make_hyperplanes

    dim = _feature_dim(source)
    hyperplanes = make_hyperplanes(dim, params.bands, params.rows, params.seed)
    broadcast = source.context.broadcast(hyperplanes)
    return source.mapPartitions(
        lambda items: _simhash_partition(
            items, broadcast.value, params.bands, params.rows, batch_size
        )
    )


def minhash_index(source, params: IndexParams):
    """``RDD[(id, vec)]`` -> ``RDD[(band_key, id)]`` with MinHash banding (A-4)."""
    from lsh.minhash import make_coefficients

    coefficients_a, coefficients_b = make_coefficients(params.hashes, params.seed)
    broadcast_a = source.context.broadcast(coefficients_a)
    broadcast_b = source.context.broadcast(coefficients_b)
    return source.mapPartitions(
        lambda items: _minhash_partition(
            items, broadcast_a.value, broadcast_b.value, params.quant, params.rows
        )
    )


def mih_index(source, params: IndexParams, bits: int = PHASH_BITS):
    """``RDD[(id, h64)]`` -> ``RDD[(bucket_key, id)]`` with multi-index hashing (A-5)."""
    return source.mapPartitions(
        lambda items: _mih_partition(items, params.segments, int(bits))
    )


def key_pairs(source, params: IndexParams, batch_size: int = BATCH_SIZE):
    """Dispatch to the family named by ``params.algo``."""
    if params.algo == "simhash":
        return simhash_index(source, params, batch_size=batch_size)
    if params.algo == "minhash":
        return minhash_index(source, params)
    if params.algo == "mih":
        return mih_index(source, params)
    raise SystemExit(f"未知算法 {params.algo!r}")


# ---------------------------------------------------------------------------
# Partitioning, statistics and output
# ---------------------------------------------------------------------------


def partition_index(pairs, partitions: int):
    """``partitionBy(P).cache()`` -- handbook B-3's output form.

    ``pipeline/query_batch.py`` (B-4) must pass the same ``P`` for its query-side
    keys, otherwise the join shuffles both sides and the co-partitioning the
    handbook asks for is lost.
    """
    partitions = int(partitions)
    if partitions <= 0:
        raise ValueError(f"partitions must be positive, got {partitions}")
    index = pairs.partitionBy(partitions).cache()
    index.count()                       # materialise now rather than per consumer
    return index


def summarise_sizes(values: np.ndarray) -> dict:
    """P50/P90/P99/max/mean of the bucket sizes -- the handbook's B-3 statistics.

    Split out from :func:`bucket_statistics` so the arithmetic can be checked
    without a Spark context.
    """
    array = np.asarray(values, dtype=np.int64).ravel()
    if array.size == 0:
        raise ValueError("no bucket sizes to summarise")
    p50, p90, p99 = (round(float(value), 2) for value in np.percentile(array, [50, 90, 99]))
    return {
        "p50": p50,
        "p90": p90,
        "p99": p99,
        "max": int(array.max()),
        "mean": round(float(array.mean()), 2),
    }


def bucket_statistics(
    index_pairs,
    images: int,
    params: IndexParams,
    tier: str,
    *,
    exact_limit: int = EXACT_BUCKET_LIMIT,
    sample_size: int = SAMPLE_SIZE,
    seed: int = 0,
) -> dict:
    """Bucket-size distribution of the ``(key, id)`` index.

    Returns a dict shaped like :data:`BUCKET_STATS_FIELDS`. ``exact`` is ``True``
    when the percentiles come from every bucket and ``False`` when the distinct
    bucket count exceeded ``exact_limit`` and ``takeSample`` was used.
    """
    counts = index_pairs.map(lambda pair: (pair[0], 1)).reduceByKey(add).cache()
    try:
        buckets = int(counts.count())
        pairs = int(index_pairs.count())
        values = counts.values()
        if buckets <= int(exact_limit):
            sizes = np.asarray(values.collect(), dtype=np.int64)
            exact = True
        else:
            sizes = np.asarray(values.takeSample(False, int(sample_size), seed=int(seed)),
                               dtype=np.int64)
            exact = False
    finally:
        counts.unpersist()

    if sizes.size == 0:
        raise SystemExit("索引为空，无法统计桶大小")

    row = {
        "algo": params.algo,
        "tier": str(tier).upper(),
        "images": int(images),
        "pairs": pairs,
        "buckets": buckets,
        "exact": "true" if exact else "false",
    }
    row.update(params.describe())
    row.update(summarise_sizes(sizes))
    return {field: row[field] for field in BUCKET_STATS_FIELDS}


def write_bucket_stats(path, stats: dict) -> Path:
    """Append-or-replace one algorithm/tier row into the bucket statistics CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            kept = [
                row for row in csv.DictReader(handle)
                if (row.get("algo"), row.get("tier")) != (stats["algo"], stats["tier"])
            ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BUCKET_STATS_FIELDS,
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in kept + [stats]:
            writer.writerow({field: row.get(field, "") for field in BUCKET_STATS_FIELDS})
    return path


@dataclass
class IndexResult:
    """What :func:`build_index` hands to B-4 and to the E4/E5 experiment scripts."""

    algo: str
    tier: str
    params: IndexParams
    index: object
    stats: dict | None = None
    stats_path: Path | None = None
    index_path: Path | None = None

    @property
    def partitions(self) -> int:
        return int(self.index.getNumPartitions())


def write_index(index, path) -> Path:
    """Persist the index as Parquet ``(band_key, id)`` for later reuse."""
    from pyspark.sql import SparkSession  # noqa: F401  (registers RDD.toDF)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = index.map(lambda pair: (int(pair[0]), int(pair[1]))).toDF(["band_key", "id"])
    frame.write.mode("overwrite").parquet(str(path))
    return path


def build_index(
    context,
    config: Config | None = None,
    algo: str = "simhash",
    tier: str | None = None,
    *,
    features_path=None,
    phash_path=None,
    params: IndexParams | None = None,
    partitions: int | None = None,
    with_stats: bool = True,
    save_index: bool = False,
    batch_size: int = BATCH_SIZE,
    exact_limit: int = EXACT_BUCKET_LIMIT,
    sample_size: int = SAMPLE_SIZE,
    seed: int = 0,
) -> IndexResult:
    """Build the bucket index of one algorithm and tier (handbook B-3).

    Called with defaults it reads the contract paths from ``Config``: white
    features for ``simhash``/``minhash`` and the pHash file for ``mih``.
    """
    config = config or load_config()
    tier = (tier or config.tier).upper()
    params = params or params_from_config(config, algo)
    if params.algo not in ALGOS:
        raise SystemExit(f"未知算法 {params.algo!r}")
    algo = params.algo
    stem = f"{algo}_{tier.lower()}"

    if algo == "mih":
        source_path = Path(phash_path) if phash_path is not None else (
            config.features_dir / f"phash_{tier.lower()}.parquet"
        )
        if not source_path.is_file():
            raise SystemExit(f"缺少 pHash：{source_path}（先跑 features.phash）")
        source = read_phash_rdd(context, source_path)
    else:
        model = str(config.feature.get("model", "dinov2"))
        source_path = Path(features_path) if features_path is not None else (
            config.features_dir / f"white_{model}_{tier.lower()}.parquet"
        )
        if not source_path.is_file():
            raise SystemExit(f"缺少白化特征：{source_path}（先跑 features.whiten --spark）")
        source = read_feature_rdd(context, source_path)

    cached_source = source.cache()
    images = int(cached_source.count())
    pairs = key_pairs(cached_source, params, batch_size=batch_size)
    index = partition_index(pairs, partitions or int(config.index.get("partitions", 8)))
    cached_source.unpersist()

    result = IndexResult(algo=algo, tier=tier, params=params, index=index)
    if with_stats:
        stats = bucket_statistics(
            index, images, params, tier,
            exact_limit=exact_limit, sample_size=sample_size, seed=seed,
        )
        result.stats = stats
        result.stats_path = write_bucket_stats(
            config.results_root / f"bucket_stats_{stem}.csv", stats
        )
    if save_index:
        result.index_path = write_index(
            index, config.results_root / f"index_{stem}"
        )
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--algo", default="simhash", choices=ALGOS)
    parser.add_argument("--tier", default=None, help="档位 S/M/L，默认取 config.yaml")
    parser.add_argument("--features", type=Path, default=None, help="白化特征 Parquet")
    parser.add_argument("--phash", type=Path, default=None, help="phash_<tier>.parquet")
    parser.add_argument("--bands", type=int, default=None, help="覆盖 b（同时改变派生种子）")
    parser.add_argument("--rows", type=int, default=None, help="覆盖 r")
    parser.add_argument("--hashes", type=int, default=None, help="MinHash 的 K")
    parser.add_argument("--quant", type=int, default=None, help="MinHash 的 Q")
    parser.add_argument("--segments", type=int, default=None, help="MIH 分段数")
    parser.add_argument("--partitions", type=int, default=None, help="n_parts，默认取 config")
    parser.add_argument("--save-index", action="store_true", help="落盘 results/index_<algo>_<tier>/")
    parser.add_argument("--no-stats", dest="stats", action="store_false", help="跳过桶大小统计")
    parser.add_argument("--local", action="store_true", help="用 local_master 而不是 Standalone")
    parser.add_argument("--master", default=None, help="直接指定 master")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context

    args = parse_args(argv)
    config = load_config()
    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"{DESCRIPTION}-{args.algo}")
    try:
        params = params_from_config(
            config, args.algo, bands=args.bands, rows=args.rows, hashes=args.hashes,
            quant=args.quant, segments=args.segments,
        )
        tier = (args.tier or config.tier).upper()
        print(f"=== B-3 建索引：algo={params.algo} tier={tier} "
              f"master={context.master} ===")
        print(f"  参数: {json.dumps({k: v for k, v in params.__dict__.items()}, ensure_ascii=False)}")

        result = build_index(
            context, config, params.algo, tier,
            features_path=args.features, phash_path=args.phash, params=params,
            partitions=args.partitions, with_stats=args.stats,
            save_index=args.save_index,
        )
        print(f"=== 已完成 ===")
        print(f"  (band_key, id) 条数 : {result.index.count()}")
        print(f"  分区数 P            : {result.partitions}")
        if result.stats:
            stats = result.stats
            print(f"  图片 / 桶           : {stats['images']} / {stats['buckets']}"
                  f"（精确={stats['exact']}）")
            print(f"  桶大小 P50/P90/P99/max: {stats['p50']:.1f} / {stats['p90']:.1f}"
                  f" / {stats['p99']:.1f} / {stats['max']:.0f}")
            print(f"  统计 CSV            : {result.stats_path}")
        if result.index_path:
            print(f"  索引落盘            : {result.index_path}")
    finally:
        context.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
