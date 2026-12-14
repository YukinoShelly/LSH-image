"""Batch query and rerank -- task B-4 of handbook v3.0 section 14.

Contract of B-4:

    ========  =====================================================================
    输出      每个查询的 ``(qid, [(id, score)...topk], cand_count)``，写入
              ``results/query_<algo>_<tier>.parquet``
    要求      查询端与索引使用同一分区器形成 co-partitioned join；``distinct``
              跨带/跨探针去重；实现 broadcast 与 join 两种重排
    验收      ``tests/test_pipeline_local.py``：``local[*]`` 小数据上与纯 NumPy
              结果逐项一致
    ========  =====================================================================

The operator chain is the one sketched in handbook 8.4/8.5::

    probe keys -> partitionBy(P) -> join(index) -> distinct -> rerank -> top-k

Two details decide whether this is cheap or a shuffle storm:

1. **The index is never reshuffled.** ``build_index`` already returned a
   ``partitionBy(P)`` RDD, so only the query side gets partitioned;
   :func:`candidate_pairs` reuses the index's own partition count. If the two
   disagree, Spark falls back to a full shuffle join and B-3's layout is wasted --
   so a mismatch is an error, not a silent slow path.
2. **Top-k is merged locally, not with ``groupByKey``.** ``distinct`` partitions by
   the hash of the whole ``(qid, id)`` tuple, so one query's candidates land in
   several partitions. Each partition reduces its own share to ``k`` entries and a
   final ``reduceByKey`` merges the partials, so no executor ever holds a query's
   entire candidate list -- which is what ``groupByKey`` would force.

``chunk`` (``config.query.chunk``) bounds the driver: queries are processed in
batches, so a huge query set never materialises at once.

Scores: ``simhash``/``minhash`` rerank on exact cosine (higher is better);
``mih`` reranks on Hamming distance (lower is better), because its candidates come
from perceptual hashes rather than feature vectors.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import argparse
import heapq
import json

import numpy as np

from common.config import Config, load_config
from pipeline.build_index import (
    ALGOS,
    PHASH_BITS,
    IndexParams,
    IndexResult,
    build_index,
    params_from_config,
    read_feature_rdd,
    read_phash_rdd,
)

__all__ = [
    "ALGOS",
    "QUERY_FIELDS",
    "QueryResult",
    "build_query_rdd",
    "candidate_pairs",
    "load_query_ids",
    "query_batch",
    "query_key_rdd",
    "rerank_broadcast",
    "rerank_hamming_broadcast",
    "rerank_join",
    "select_top",
    "summarise",
    "top_k",
    "write_query_parquet",
]

DESCRIPTION = "批量查询与重排（契约 B-4）"

#: One row per query; ``topk_ids``/``topk_scores`` are aligned arrays.
QUERY_FIELDS = ["qid", "topk_ids", "topk_scores", "cand_count"]

#: ``True`` means smaller is better (Hamming), ``False`` means cosine.
ASCENDING = {"simhash": False, "minhash": False, "mih": True}


# ---------------------------------------------------------------------------
# Query side
# ---------------------------------------------------------------------------


def load_query_ids(config: Config, tier: str | None = None) -> np.ndarray:
    """Return the tier's query ids in ascending order.

    Query membership lives in the images Parquet (contract 16.1, column
    ``is_query``), the same source ``eval.brute_force`` uses for the ground truth,
    so B-4 and A-6 can never disagree about what a query is.
    """
    from eval.brute_force import load_ground_truth

    ids, _groups, is_query = load_ground_truth(config.data_root / "parquet")
    selected = np.asarray(ids)[np.asarray(is_query)]
    if selected.size == 0:
        raise SystemExit(f"档位 {tier or config.tier} 没有查询（is_query 全为假）")
    return np.sort(selected.astype(np.int64))


def source_rdd(context, config: Config, tier: str, algo: str,
               features_path=None, phash_path=None):
    """``RDD[(id, vec|code)]`` for the whole library of one algorithm."""
    if algo == "mih":
        path = Path(phash_path) if phash_path is not None else (
            config.features_dir / f"phash_{tier.lower()}.parquet"
        )
        if not path.is_file():
            raise SystemExit(f"缺少 pHash：{path}（先跑 features.phash）")
        return read_phash_rdd(context, path)

    model = str(config.feature.get("model", "dinov2"))
    path = Path(features_path) if features_path is not None else (
        config.features_dir / f"white_{model}_{tier.lower()}.parquet"
    )
    if not path.is_file():
        raise SystemExit(f"缺少白化特征：{path}（先跑 features.whiten --spark）")
    return read_feature_rdd(context, path)


def build_query_rdd(context, config: Config, tier: str, query_ids, *,
                    algo: str = "simhash", features_path=None, phash_path=None):
    """Return ``RDD[(qid, vec|code)]`` restricted to ``query_ids``."""
    wanted = {int(value) for value in np.asarray(query_ids).ravel()}
    if not wanted:
        raise SystemExit("查询集为空")
    broadcast = context.broadcast(wanted)
    source = source_rdd(context, config, tier, algo,
                        features_path=features_path, phash_path=phash_path)
    return source.filter(lambda pair: int(pair[0]) in broadcast.value)


def normalise(vector):
    """Unit-length copy of a feature vector, in the dtype the rerank uses."""
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array


# ---------------------------------------------------------------------------
# Probe keys -- the query-side counterpart of B-3's index keys
# ---------------------------------------------------------------------------


def _simhash_keys_partition(items, hyperplanes, bands, rows, probes):
    from lsh.multiprobe import probe_keys
    from lsh.simhash import project

    ids, vectors = [], []
    for qid, vector in items:
        ids.append(int(qid))
        vectors.append(np.asarray(vector, dtype=np.float64))
    if not ids:
        return
    projections = project(np.asarray(vectors, dtype=np.float64), hyperplanes)
    for position, qid in enumerate(ids):
        for key in probe_keys(projections[position], bands, rows, probes):
            yield int(key), qid


def _minhash_keys_partition(items, coefficients_a, coefficients_b, quant, rows):
    from lsh.banding import minhash_band_keys
    from lsh.minhash import minhash_signature, to_multiset_counts

    for qid, vector in items:
        multiplicities = to_multiset_counts(vector, quant=quant)
        signature = minhash_signature(multiplicities, coefficients_a, coefficients_b, quant=quant)
        for key in minhash_band_keys(signature, rows):
            yield int(key), int(qid)


def _mih_keys_partition(items, segments, bits):
    from lsh.mih import mih_keys

    for qid, code in items:
        for key in mih_keys(int(code), segments=segments, bits=bits):
            yield int(key), int(qid)


def query_key_rdd(query_rdd, params: IndexParams, probes: int | None = None):
    """``RDD[(qid, vec|code)]`` -> ``RDD[(bucket_key, qid)]``.

    Multi-probe applies to SimHash only: flipping the ``m`` bits closest to the
    hyperplane needs the raw projections, which MinHash and MIH do not have.
    Asking for probes on those families is an error rather than a silent no-op,
    because a silently ignored ``m`` would make E2 report the wrong geometry.
    """
    if params.algo in ("minhash", "mih") and probes not in (None, 0):
        raise SystemExit(f"{params.algo} 不支持多探针（只有 SimHash 有投影符号可翻转）")

    if params.algo == "simhash":
        from lsh.simhash import make_hyperplanes

        sample = query_rdd.take(1)
        if not sample:
            raise SystemExit("查询集为空")
        dim = int(np.asarray(sample[0][1]).size)
        hyperplanes = make_hyperplanes(dim, params.bands, params.rows, params.seed)
        broadcast = query_rdd.context.broadcast(hyperplanes)
        chosen = int(probes or 0)
        return query_rdd.mapPartitions(
            lambda items: _simhash_keys_partition(
                items, broadcast.value, params.bands, params.rows, chosen
            )
        )

    if params.algo == "minhash":
        from lsh.minhash import make_coefficients

        coefficients_a, coefficients_b = make_coefficients(params.hashes, params.seed)
        broadcast_a = query_rdd.context.broadcast(coefficients_a)
        broadcast_b = query_rdd.context.broadcast(coefficients_b)
        return query_rdd.mapPartitions(
            lambda items: _minhash_keys_partition(
                items, broadcast_a.value, broadcast_b.value, params.quant, params.rows
            )
        )

    return query_rdd.mapPartitions(
        lambda items: _mih_keys_partition(items, params.segments, PHASH_BITS)
    )


# ---------------------------------------------------------------------------
# Co-partitioned join and de-duplication
# ---------------------------------------------------------------------------


def candidate_pairs(index, probe_keys, partitions: int | None = None):
    """``RDD[(bucket_key, id)]`` + ``RDD[(bucket_key, qid)]`` -> ``RDD[(qid, id)]``.

    The query side is partitioned with the index's own partition count so the join
    stays co-partitioned (handbook 8.5). ``distinct`` then drops the duplicates
    that come from several bands and several probes hitting the same image; note
    that it partitions by the hash of ``(qid, id)``, so one query's candidates end
    up spread over several partitions.
    """
    current = int(index.getNumPartitions())
    chosen = int(partitions if partitions is not None else current)
    if chosen != current:
        raise SystemExit(
            f"分区数不一致：索引 {current}、查询 {chosen}。"
            "两端必须相同，否则会退化成全量 Shuffle join（handbook 8.5）"
        )
    aligned = probe_keys.partitionBy(chosen)
    pairs = index.join(aligned).map(lambda pair: (pair[1][1], pair[1][0]))
    # A query must never be its own candidate: handbook 9.2 defines ``ranked_ids``
    # as already excluding the query, and ``eval.metrics.average_precision`` counts
    # it that way. Leaving it in puts the query at rank 1 (cosine 1.0) and pushes
    # every real hit down one place, which halves AP for single-positive queries.
    return pairs.filter(lambda pair: pair[0] != pair[1]).distinct()


# ---------------------------------------------------------------------------
# Rerank
# ---------------------------------------------------------------------------


def _rank_key(ascending: bool):
    """Sort key putting the best candidates first, ties broken by ascending id."""
    if ascending:
        return lambda entry: (entry[1], entry[0])
    return lambda entry: (-entry[1], entry[0])


def select_top(entries, k: int, ascending: bool):
    """Return ``(candidate_count, [(id, score), ...])`` for one query's entries."""
    ranked = heapq.nsmallest(int(k), entries, key=_rank_key(ascending))
    return len(entries), [(int(image_id), float(score)) for image_id, score in ranked]


def merge_top(left, right, k: int, ascending: bool):
    """Combine two ``(count, topk)`` partial results of the same query."""
    return (
        left[0] + right[0],
        heapq.nsmallest(int(k), left[1] + right[1], key=_rank_key(ascending)),
    )


def rerank_broadcast(candidates, db_ids, db_matrix, query_vectors, k, ascending):
    """Score candidates against a broadcast copy of the database vectors.

    ``db_ids`` and ``db_matrix`` are aligned (row order matters); ``query_vectors``
    maps ``qid -> unit vector``. This is handbook 8.5's form and is fine for the
    S/M tiers (32k x 256 float32 = 33 MB); the ``join`` mode exists for libraries
    that no longer fit on the driver.
    """
    id_to_row = {int(image_id): row for row, image_id in enumerate(db_ids)}
    row_to_id = np.asarray(db_ids, dtype=np.int64)
    broadcast_matrix = candidates.context.broadcast(np.asarray(db_matrix, dtype=np.float32))
    broadcast_rows = candidates.context.broadcast(id_to_row)
    broadcast_vectors = candidates.context.broadcast(dict(query_vectors))

    def partition(items):
        grouped = defaultdict(list)
        for qid, image_id in items:
            row = broadcast_rows.value.get(int(image_id))
            if row is not None:
                grouped[int(qid)].append(row)
        for qid, rows in grouped.items():
            vector = broadcast_vectors.value.get(qid)
            if vector is None:
                continue
            indices = np.asarray(rows, dtype=np.int64)
            scores = broadcast_matrix.value[indices] @ vector
            entries = list(zip(row_to_id[indices].tolist(), scores.tolist()))
            yield qid, select_top(entries, k, ascending)

    return candidates.mapPartitions(partition)


def rerank_hamming_broadcast(candidates, db_ids, db_codes, query_codes, k):
    """MIH rerank on Hamming distance; smaller is better (handbook A-5)."""
    id_to_row = {int(image_id): row for row, image_id in enumerate(db_ids)}
    row_to_id = np.asarray(db_ids, dtype=np.int64)
    broadcast_codes = candidates.context.broadcast(np.asarray(db_codes, dtype=np.uint64))
    broadcast_rows = candidates.context.broadcast(id_to_row)
    broadcast_queries = candidates.context.broadcast(dict(query_codes))

    def partition(items):
        grouped = defaultdict(list)
        for qid, image_id in items:
            row = broadcast_rows.value.get(int(image_id))
            if row is not None:
                grouped[int(qid)].append(row)
        for qid, rows in grouped.items():
            code = broadcast_queries.value.get(qid)
            if code is None:
                continue
            indices = np.asarray(rows, dtype=np.int64)
            distances = np.bitwise_count(
                broadcast_codes.value[indices] ^ np.uint64(code)
            ).astype(np.float64)
            entries = list(zip(row_to_id[indices].tolist(), distances.tolist()))
            yield qid, select_top(entries, k, True)

    return candidates.mapPartitions(partition)


def top_k(scored, k: int, ascending: bool):
    """Collapse ``RDD[(qid, (id, score))]`` into per-query top-k with a count."""

    def partition(items):
        grouped = defaultdict(list)
        for qid, entry in items:
            grouped[int(qid)].append(entry)
        for qid, entries in grouped.items():
            yield qid, select_top(entries, k, ascending)

    return scored.mapPartitions(partition).reduceByKey(
        lambda left, right: merge_top(left, right, k, ascending)
    )


def rerank_join(candidates, db_features, query_features, k, ascending):
    """Score candidates by joining the database and query feature RDDs.

    Used when the feature table is too large to broadcast: candidates join onto
    the database vectors (shuffle by id), then onto the query vectors (shuffle by
    qid), and the dot product happens once both sides are in hand.
    """
    by_id = candidates.map(lambda pair: (int(pair[1]), int(pair[0])))
    with_db = by_id.join(db_features).map(
        lambda pair: (int(pair[1][0]), (int(pair[0]), pair[1][1]))
    )
    scored = with_db.join(query_features).map(
        lambda pair: (
            int(pair[0]),
            (int(pair[1][0][0]), float(np.dot(pair[1][0][1], pair[1][1]))),
        )
    )
    return top_k(scored, k, ascending)


# ---------------------------------------------------------------------------
# Result container and output
# ---------------------------------------------------------------------------


@dataclass
class QueryResult:
    algo: str
    tier: str
    params: IndexParams
    probes: int
    k: int
    rerank: str
    rows: list = field(default_factory=list)
    path: Path | None = None
    summary: dict = field(default_factory=dict)

    @property
    def queries(self) -> int:
        return len(self.rows)


def write_query_parquet(rows, path) -> Path:
    """Write ``results/query_<algo>_<tier>.parquet`` (DataFrame for Parquet only)."""
    from pyspark.sql import SparkSession

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    session = SparkSession.builder.getOrCreate()
    payload = [
        (int(row["qid"]),
         [int(value) for value in row["topk_ids"]],
         [float(value) for value in row["topk_scores"]],
         int(row["cand_count"]))
        for row in rows
    ]
    schema = "qid long, topk_ids array<long>, topk_scores array<float>, cand_count long"
    session.createDataFrame(payload, schema=schema).write.mode("overwrite").parquet(str(path))
    return path


def summarise(rows, n_db: int) -> dict:
    """Mean candidate count, candidate rate and top-k fill for one run."""
    from eval.metrics import candidate_rate

    if not rows:
        return {}
    counts = [row["cand_count"] for row in rows]
    lengths = [len(row["topk_ids"]) for row in rows]
    return {
        "queries": len(rows),
        "n_db": int(n_db),
        "mean_candidates": round(float(np.mean(counts)), 2),
        "cand_rate": round(candidate_rate(counts, int(n_db)), 6),
        "mean_topk": round(float(np.mean(lengths)), 2),
        "min_topk": int(min(lengths)),
        "queries_without_candidates": int(sum(1 for value in counts if value == 0)),
    }


def load_database(context, config: Config, tier: str, algo: str,
                  features_path=None, phash_path=None):
    """Collect the library side once (broadcast rerank only)."""
    collected = source_rdd(context, config, tier, algo,
                           features_path=features_path, phash_path=phash_path).collect()
    if not collected:
        raise SystemExit("图库为空")
    ids = np.asarray([image_id for image_id, _ in collected], dtype=np.int64)
    if algo == "mih":
        return ids, np.asarray([code for _, code in collected], dtype=np.uint64)
    matrix = np.asarray([vector for _, vector in collected], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return ids, matrix / norms


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def query_batch(
    context,
    config: Config | None = None,
    algo: str = "simhash",
    tier: str | None = None,
    *,
    index_result: IndexResult | None = None,
    params: IndexParams | None = None,
    probe_count: int | None = None,
    topk: int | None = None,
    rerank: str | None = None,
    chunk: int | None = None,
    query_ids=None,
    features_path=None,
    phash_path=None,
    partitions: int | None = None,
) -> QueryResult:
    """Run the whole B-4 chain and return the per-query rankings."""
    config = config or load_config()
    tier = (tier or config.tier).upper()
    params = params or params_from_config(config, algo)
    algo = params.algo
    if algo not in ALGOS:
        raise SystemExit(f"未知算法 {algo!r}")

    probes = int(probe_count if probe_count is not None
                 else (config.simhash.get("multiprobe_m", 0) if algo == "simhash" else 0))
    k = int(topk if topk is not None else config.query.get("topk", 100))
    mode = str(rerank if rerank is not None else config.query.get("rerank", "broadcast"))
    if mode not in ("broadcast", "join"):
        raise SystemExit(f"未知重排方式 {mode!r}，可选 broadcast / join")
    if mode == "join" and algo == "mih":
        raise SystemExit("mih 不支持 rerank=join：pHash 每条只有 8 字节，broadcast 永远更划算")
    batch = int(chunk if chunk is not None else config.query.get("chunk", 64))
    if batch <= 0 or k <= 0:
        raise SystemExit("chunk 和 topk 都必须为正")

    if index_result is None:
        index_result = build_index(
            context, config, algo, tier, params=params,
            features_path=features_path, phash_path=phash_path,
            partitions=partitions, with_stats=False,
        )
    index = index_result.index
    partition_count = int(index.getNumPartitions())

    if query_ids is None:
        query_ids = load_query_ids(config, tier)
    query_ids = np.sort(np.asarray(query_ids, dtype=np.int64))
    ascending = ASCENDING[algo]

    db_ids = db_payload = None
    db_features = None
    if mode == "broadcast":
        db_ids, db_payload = load_database(
            context, config, tier, algo, features_path=features_path, phash_path=phash_path
        )
    else:
        # The join mode must normalise the *library* side too: ``load_database``
        # does it for the broadcast path, and skipping it here would score
        # ``dot(v, q)`` instead of ``cos`` for any vector that is not already unit
        # length, making the two rerank modes disagree.
        db_features = source_rdd(
            context, config, tier, algo, features_path=features_path, phash_path=phash_path
        ).map(lambda pair: (int(pair[0]), normalise(pair[1])))

    shards = []
    for start in range(0, query_ids.size, batch):
        subset = query_ids[start:start + batch]
        queries = build_query_rdd(
            context, config, tier, subset, algo=algo,
            features_path=features_path, phash_path=phash_path,
        ).cache()
        keys = query_key_rdd(queries, params, probes)
        candidates = candidate_pairs(index, keys, partition_count).cache()

        if mode == "broadcast":
            if algo == "mih":
                codes = {int(qid): int(code) for qid, code in queries.collect()}
                shard = rerank_hamming_broadcast(candidates, db_ids, db_payload, codes, k)
            else:
                vectors = {int(qid): normalise(vector) for qid, vector in queries.collect()}
                shard = rerank_broadcast(candidates, db_ids, db_payload, vectors, k, ascending)
        else:
            query_features = queries.map(lambda pair: (int(pair[0]), normalise(pair[1])))
            shard = rerank_join(candidates, db_features, query_features, k, ascending)

        shards.append(shard)
        queries.unpersist()
        candidates.unpersist()

    merged = shards[0]
    for extra in shards[1:]:
        merged = merged.union(extra)
    ranked = merged.reduceByKey(
        lambda left, right: merge_top(left, right, k, ascending)
    ).sortByKey()

    # One row per requested query -- including the ones whose candidate set is
    # empty: ``cand_count = 0`` is information, and dropping the row would make the
    # result shorter than the query set and skew every average over it.
    collected = {int(qid): payload for qid, payload in ranked.collect()}
    rows = []
    for qid in sorted(int(value) for value in query_ids):
        payload = collected.get(qid, (0, []))
        rows.append({
            "qid": qid,
            "topk_ids": [pair[0] for pair in payload[1]],
            "topk_scores": [pair[1] for pair in payload[1]],
            "cand_count": int(payload[0]),
        })

    n_db = int(db_ids.size) if db_ids is not None else int(
        source_rdd(context, config, tier, algo,
                   features_path=features_path, phash_path=phash_path).count()
    )
    result = QueryResult(algo=algo, tier=tier, params=params, probes=probes, k=k,
                         rerank=mode, rows=rows)
    result.summary = summarise(rows, n_db)
    result.path = write_query_parquet(
        rows, config.results_root / f"query_{algo}_{tier.lower()}.parquet"
    )
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--algo", default="simhash", choices=ALGOS)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--probes", type=int, default=None, help="多探针 m（仅 SimHash）")
    parser.add_argument("--rerank", default=None, choices=("broadcast", "join"))
    parser.add_argument("--chunk", type=int, default=None)
    parser.add_argument("--partitions", type=int, default=None)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--phash", type=Path, default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context

    args = parse_args(argv)
    config = load_config()
    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"{DESCRIPTION}-{args.algo}")
    try:
        params = params_from_config(config, args.algo)
        tier = (args.tier or config.tier).upper()
        print(f"=== B-4 批量查询：algo={params.algo} tier={tier} master={context.master} ===")
        result = query_batch(
            context, config, params.algo, tier, params=params,
            probe_count=args.probes, topk=args.topk, rerank=args.rerank,
            chunk=args.chunk, partitions=args.partitions,
            features_path=args.features, phash_path=args.phash,
        )
        print("=== 已完成 ===")
        print(f"  查询数 / k / m : {result.queries} / {result.k} / {result.probes}")
        print(f"  重排方式       : {result.rerank}")
        print(f"  摘要           : {json.dumps(result.summary, ensure_ascii=False)}")
        print(f"  结果 Parquet   : {result.path}")
    finally:
        context.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
